"""Group the locally archived champion checkpoints by method and seed."""

import os
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from mfm.models.checkpoints import read_run_summary, resolve_checkpoint
from mfm.paths import OUTPUTS


def _method_name(run, config):
    prefix = run.name.split("_maze_", 1)[0]
    baselines = {
        "ppo": "seq-ppo",
        "a2c": "seq-a2c",
        "mixed_ppo": "mixed-ppo",
        "alp_gmm_ppo": "alp-gmm-ppo",
        "idea1_coord_rehearsal": "m1",
        "idea2_maskable_coord_plr": "m2",
    }
    if prefix in baselines:
        return baselines[prefix]

    method = prefix.split("_", 1)[0]
    if not re.fullmatch(r"m\d+[ab]?", method):
        return None
    extractor = config.get("extractor")
    if method in ("m10a", "m11", "m12", "m13") and extractor == "simba_coord":
        return f"{method}-simba"
    if method in ("m11", "m12", "m13") and extractor == "drc_plan":
        return f"{method}-drc"
    return method


def _link(alias, target):
    alias.parent.mkdir(parents=True, exist_ok=True)
    relative_target = os.path.relpath(target, alias.parent)
    if alias.is_symlink():
        if os.readlink(alias) == relative_target:
            return
    elif alias.exists():
        raise FileExistsError(f"Refusing to replace existing artifact: {alias}")

    with TemporaryDirectory(dir=alias.parent) as temp:
        pending = Path(temp) / alias.name
        pending.symlink_to(relative_target, target_is_directory=target.is_dir())
        pending.replace(alias)


def organize_checkpoints(outputs=OUTPUTS):
    """Index available checkpoints by validation score without copying weights."""
    catalog = outputs / "checkpoints"
    methods = defaultdict(list)
    for run in sorted((outputs / "champions").glob("*/")):
        summary = read_run_summary(run)
        config = summary.get("config", {})
        method = _method_name(run, config)
        seed = config.get("seed")
        win_rate = summary.get("best_val_win_rate")
        if method is None or seed is None or win_rate is None:
            continue
        try:
            metadata = resolve_checkpoint(run)
        except FileNotFoundError:
            continue
        if metadata["checkpoint_tag"] != "final":
            continue
        spl = summary.get("best_val_spl")
        if spl is None and summary.get("best"):
            selected = next(
                (row for row in summary.get("evaluations", []) if row.get("checkpoint") == summary["best"]),
                {},
            )
            spl = selected.get("mean_spl")
        score = (win_rate, spl if spl is not None else -1.0, -seed)
        methods[method].append((score, run))

    for method, entries in sorted(methods.items()):
        best = max(entries)[1]
        _link(catalog / method / "best", best)
        seeds = {}
        for score, run in sorted(entries, reverse=True):
            seeds.setdefault(-score[2], run)
        for seed, run in sorted(seeds.items()):
            _link(catalog / method / f"seed-{seed}", run)
        print(f"{method}: best = {best.name} ({len(seeds)} seed(s))")

    risk_head = outputs / "evals" / "m18_action_risk" / "head.pt"
    if risk_head.is_file():
        _link(catalog / "m18" / "head.pt", risk_head)
        actor = catalog / "m14" / "seed-0"
        if actor.is_dir():
            _link(catalog / "m18" / "base", actor)
        print("m18: action-risk head")


if __name__ == "__main__":
    organize_checkpoints()
