"""Build a versioned scenario dataset.

    python -m mfm.dataset.builder --version maze_v1 --levels 1-9 --per-level 100

Every accepted scenario has a valid static map, a unique terrain within its
level and a recorded action sequence that wins when replayed in ``MazeEnv``.
The output is written to a temporary folder and moved into place at the end.
"""

import argparse
import copy
import dataclasses
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from mfm.config.curriculum import CURRICULUM
from mfm.dataset.schema import SCHEMA_VERSION, Scenario, layout_id, separate
from mfm.dataset.splitter import split_scenarios
from mfm.dataset.statistics import summarize
from mfm.dataset.storage import checksums, dataset_path, write_json, write_level
from mfm.env.rules import RULES_VERSION
from mfm.env.tiles import Tile
from mfm.generation.enemies import spawn_enemies
from mfm.generation.generator import GenerationError, ProceduralMapGenerator
from mfm.solvers.replay import find_witness, verify_replay
from mfm.solvers.state_space import solve
from mfm.validation.maps import analyze, validate

GENERATOR = "bsp"
SEED_STRIDE = 1_000_000


def parse_levels(text):
    """Accept "1-9", "1,3,5" or a mix such as "1-3,9"."""
    levels = set()
    for part in str(text).split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            levels.update(range(lo, hi + 1))
        elif part.strip():
            levels.add(int(part))
    unknown = levels - set(CURRICULUM)
    if not levels or unknown:
        raise ValueError(f"Unknown levels: {sorted(unknown) or text}")
    return sorted(levels)


def candidate_routes(md):
    """Prefer a route around traps, then the plain shortest route."""
    safe = {**md, "floors": [g.copy() for g in md["floors"]]}
    for grid in safe["floors"]:
        grid.flags.writeable = True
        grid[grid == Tile.TRAP] = Tile.WALL
    routes = [solve(safe), solve(md)]
    unique = []
    for route in routes:
        if route is not None and route not in unique:
            unique.append(route)
    return unique


def make_scenario(level, seed, config):
    """Return (scenario, None) or (None, rejection_reason). Never raises on bad maps."""
    try:
        md = ProceduralMapGenerator(seed).generate(config)
    except GenerationError:
        return None, "generation_failed"
    ok, reason = validate(md, config)
    if not ok:
        return None, reason
    try:
        enemies = spawn_enemies(md, config, seed)
    except ValueError:
        return None, "enemy_spawn_failed"
    terrain, _ = separate(md)
    draft = Scenario(
        "draft",
        layout_id(terrain),
        level,
        seed,
        md,
        config,
        enemies,
        analyze(md, config),
    )
    for route in candidate_routes(md):
        actions = find_witness(draft, route)
        if actions is not None:
            return Scenario(
                draft.scenario_id,
                draft.layout_id,
                level,
                seed,
                md,
                config,
                enemies,
                {**draft.metrics, "solution_length": len(actions)},
                actions,
            ), None
    return None, "no_winning_replay"


def build_level(level, per_level, base_seed, max_attempts):
    """Scan consecutive seeds until enough distinct verified terrains are found."""
    config = copy.deepcopy(CURRICULUM[level])
    accepted, seen, rejected = [], set(), Counter()
    first = base_seed + level * SEED_STRIDE
    attempts = 0
    while len(accepted) < per_level and attempts < max_attempts:
        seed = first + attempts
        attempts += 1
        scenario, reason = make_scenario(level, seed, config)
        if scenario is not None and scenario.layout_id in seen:
            scenario, reason = None, "duplicate_layout"
        if scenario is None:
            rejected[reason] += 1
            continue
        seen.add(scenario.layout_id)
        sid = f"L{level:02d}_S{len(accepted):04d}"
        accepted.append(dataclasses.replace(scenario, scenario_id=sid))
    if len(accepted) < per_level:
        raise RuntimeError(
            f"Level {level}: only {len(accepted)}/{per_level} scenarios "
            f"after {attempts} seeds, rejections {dict(rejected)}"
        )
    return accepted, {
        "attempts": attempts,
        "rejections": dict(sorted(rejected.items())),
    }


def build(
    version, levels, per_level=100, seed=0, max_attempts=None, force=False, log=print
):
    """Create ``datasets/<version>`` and return its path."""
    dest = dataset_path(version)
    if dest.exists() and not force:
        raise FileExistsError(f"{dest} exists, use --force to rebuild")
    max_attempts = max_attempts or per_level * 20
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    try:
        scenarios, report = [], {}
        for level in levels:
            level_scenarios, report[str(level)] = build_level(
                level, per_level, seed, max_attempts
            )
            for scenario in level_scenarios:
                verify_replay(scenario)
            write_level(tmp, level, level_scenarios)
            scenarios.extend(level_scenarios)
            info = report[str(level)]
            log(
                f"Level {level}: {per_level} scenarios, {info['attempts']} seeds, "
                f"rejections {info['rejections']}"
            )
        splits = split_scenarios(scenarios, seed)
        for name, ids in splits.items():
            write_json(tmp / "splits" / f"{name}.json", ids)
        write_json(
            tmp / "generation_config.json",
            {
                "generator": GENERATOR,
                "seed": seed,
                "seed_stride": SEED_STRIDE,
                "per_level": per_level,
                "levels": {str(lv): CURRICULUM[lv] for lv in levels},
            },
        )
        write_json(tmp / "build_report.json", report)
        write_json(tmp / "statistics.json", summarize(scenarios, splits))
        write_json(
            tmp / "manifest.json",
            {
                "name": dest.name,
                "schema_version": SCHEMA_VERSION,
                "rules_version": RULES_VERSION,
                "generator": GENERATOR,
                "scenario_count": len(scenarios),
                "levels": levels,
                "split_sizes": {k: len(v) for k, v in splits.items()},
                "checksums": checksums(tmp),
            },
        )
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a verified maze dataset")
    parser.add_argument("--version", default="maze_v1", help="name or path")
    parser.add_argument("--levels", default="1-9", help='e.g. "1-9" or "1,5,9"')
    parser.add_argument("--per-level", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument(
        "--force", action="store_true", help="replace an existing version"
    )
    args = parser.parse_args(argv)
    path = build(
        args.version,
        parse_levels(args.levels),
        args.per_level,
        args.seed,
        args.max_attempts,
        args.force,
    )
    print(f"Dataset written to {path}")


if __name__ == "__main__":
    main()
