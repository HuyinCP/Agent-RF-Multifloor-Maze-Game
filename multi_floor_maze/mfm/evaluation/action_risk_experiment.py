"""Select an action-risk penalty on validation, then run a paired M14 benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from mfm.evaluation.benchmark import _benchmark_one_worker, resolve_checkpoint


STRENGTHS = (0.0, 0.5, 1.0, 2.0, 4.0)
SUITES = ("dataset_eval", "procedural_eval", "ood_eval")
HARD_LEVELS = (7, 8, 9)


def _write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _run_grid(args, directory, split, strengths, maps, seed_base):
    directory.mkdir(parents=True, exist_ok=True)
    tasks = []
    for strength in strengths:
        for seed, spec in args.models.items():
            tasks.append((
                spec, f"s{seed}_lambda_{strength:g}", f"lambda_{strength:g}", args.dataset,
                split, maps, maps, seed_base, str(directory), False, args.head, strength,
            ))

    results = {strength: {} for strength in strengths}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for future in as_completed([pool.submit(_benchmark_one_worker, task) for task in tasks]):
            report = future.result()
            results[report["risk_strength"]][report["seed"]] = report
            wins = report["dataset_eval"]["overall"]["outcomes"]["win"]
            print(f"{directory.name} {report['label']}: dataset wins={wins}", flush=True)
    return results


def select_strength(validation):
    baseline_reports = validation[0.0]
    scores = {}
    for strength, reports in validation.items():
        episodes = [ep for report in reports.values() for ep in report["dataset_eval"]["episodes"]]
        hard = [ep for ep in episodes if ep["level"] in HARD_LEVELS]
        easy_regressions = 0
        for seed, report in reports.items():
            easy_wins = {
                ep["scenario_id"] for ep in baseline_reports[seed]["dataset_eval"]["episodes"]
                if ep["win"] and ep["level"] not in HARD_LEVELS
            }
            easy_regressions += sum(
                not ep["win"] and ep["scenario_id"] in easy_wins for ep in report["dataset_eval"]["episodes"]
            )
        scores[strength] = {
            "hard_wins": sum(ep["win"] for ep in hard),
            "hard_deaths": sum(ep["outcome"] == "death" for ep in hard),
            "hard_spl": float(np.mean([ep["spl"] for ep in hard])),
            "easy_wins": sum(ep["win"] for ep in episodes if ep["level"] not in HARD_LEVELS),
            "easy_regressions": easy_regressions,
        }

    def rank(strength):
        score = scores[strength]
        return score["hard_wins"], -score["hard_deaths"], score["hard_spl"], -strength

    selected = max((strength for strength in scores if strength > 0), key=rank)
    candidate = scores[selected]
    baseline = scores[0.0]
    passes = candidate["hard_wins"] > baseline["hard_wins"] and candidate["easy_regressions"] == 0
    return {
        "candidate_strength": selected,
        "passes_validation_gate": passes,
        "scores": scores,
    }


def _paired_rows(reports, strength, suite):
    pairs = []
    for seed, baseline in sorted(reports[0.0].items()):
        candidate = reports[strength][seed]
        key = "scenario_id" if suite == "dataset_eval" else "map_seed"
        left = {ep[key]: ep for ep in baseline[suite]["episodes"]}
        right = {ep[key]: ep for ep in candidate[suite]["episodes"]}
        if left.keys() != right.keys():
            raise ValueError(f"Unmatched maps for seed {seed}, {suite}")
        pairs.extend((seed, map_id, left[map_id], right[map_id]) for map_id in sorted(left))
    return pairs


def _describe_pairs(rows):
    if not rows:
        raise ValueError("No matched evaluation episodes")
    per_map = {}
    for _, map_id, before, after in rows:
        per_map.setdefault((before["level"], map_id), []).append(int(after["win"]) - int(before["win"]))
    # The same map is tried by all three policies. Resample maps within level,
    # carrying their checkpoint outcomes together in every replicate.
    rng = np.random.default_rng(180)
    boot = np.zeros(2000)
    for level in sorted({level for level, _ in per_map}):
        deltas = np.array([sum(values) for (lev, _), values in per_map.items() if lev == level])
        samples = rng.integers(len(deltas), size=(len(boot), len(deltas)))
        boot += deltas[samples].sum(axis=1)
    lo, hi = np.quantile(boot / len(rows), (0.025, 0.975))
    result = {
        "episodes_per_arm": len(rows),
        "distinct_maps": len(per_map),
        "rescued": sum(not before["win"] and after["win"] for _, _, before, after in rows),
        "lost": sum(before["win"] and not after["win"] for _, _, before, after in rows),
        "win_delta_map_bootstrap_95": [float(lo), float(hi)],
    }
    for label, arm_idx in (("baseline", 2), ("candidate", 3)):
        episodes = [row[arm_idx] for row in rows]
        spl = [ep["spl"] for ep in episodes if ep["spl"] is not None]
        result[label] = {
            **{outcome: sum(ep["outcome"] == outcome for ep in episodes) for outcome in ("win", "death", "timeout")},
            "mean_spl": float(np.mean(spl)) if spl else None,
            "steps": sum(ep["steps"] for ep in episodes),
            "gate_steps": sum(ep["risk_gate_steps"] for ep in episodes),
            "action_changes": sum(ep["risk_action_changes"] for ep in episodes),
        }
    return result


def summarize(reports, strength, suites):
    summary = {}
    for suite in suites:
        rows = _paired_rows(reports, strength, suite)
        summary[suite] = {
            "overall": _describe_pairs(rows),
            "hard": _describe_pairs([row for row in rows if row[2]["level"] in HARD_LEVELS]),
            "l9": _describe_pairs([row for row in rows if row[2]["level"] == 9]),
            "hard_by_seed": {
                seed: _describe_pairs([row for row in rows if row[0] == seed and row[2]["level"] in HARD_LEVELS])
                for seed in reports[0.0]
            },
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=3, required=True, help="Three masked M14 run directories")
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--dataset", default="maze_v1")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    seeds = [resolve_checkpoint(spec)["seed"] for spec in args.models]
    if set(seeds) != {0, 1, 2}:
        parser.error("Pass M14 runs for seeds 0, 1 and 2")
    args.models = dict(zip(seeds, args.models))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    validation = _run_grid(args, args.output_dir / "validation", "validation", STRENGTHS, 0, 20000)
    selection = select_strength(validation)
    _write_json(args.output_dir / "selection.json", selection)
    strength = selection["candidate_strength"]
    print(f"Locked candidate lambda={strength:g} | validation gate={selection['passes_validation_gate']}", flush=True)

    original = _run_grid(args, args.output_dir / "original_maps", "test", (0.0, strength), 30, 20000)
    _write_json(args.output_dir / "original_paired.json", summarize(original, strength, SUITES))
    fresh = _run_grid(args, args.output_dir / "fresh_maps", "test", (0.0, strength), 30, 120000)
    _write_json(args.output_dir / "fresh_paired.json", summarize(fresh, strength, SUITES[1:]))


if __name__ == "__main__":
    main()
