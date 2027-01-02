"""Merge per-model maze_v1 test benchmarks into one master summary.

Usage:
    python -m mfm.evaluation.merge_benchmarks
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mfm.evaluation.benchmark import group_seed_results
from mfm.paths import EVALS_DIR


def merge_benchmarks(evals_dir: Path = EVALS_DIR, out_dir: Path | None = None) -> dict:
    """Rebuild the paper benchmark from comparable per-model test reports."""
    target = out_dir or (evals_dir / "final_unified_benchmark")
    target.mkdir(parents=True, exist_ok=True)

    reports_by_label: dict[str, tuple[Path, dict]] = {}
    for sub in sorted(evals_dir.iterdir()):
        if not sub.is_dir() or sub.resolve() == target.resolve():
            continue
        for jf in sorted(sub.glob("*.json")):
            if jf.name == "summary.json":
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            dataset_eval = data.get("dataset_eval") if isinstance(data, dict) else None
            if not isinstance(dataset_eval, dict):
                continue
            if dataset_eval.get("dataset") != "maze_v1" or dataset_eval.get("split") != "test":
                continue
            label = data.get("label") or jf.stem
            # Prefer newer mtime if the same label appears in multiple dirs.
            prev = reports_by_label.get(label)
            if prev is None or jf.stat().st_mtime >= prev[0].stat().st_mtime:
                reports_by_label[label] = (jf, data)

    reports: list[dict] = []
    for label in sorted(reports_by_label):
        src_path, data = reports_by_label[label]
        dst_path = target / f"{label}.json"
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        reports.append(data)

    summary = {
        "dataset": "maze_v1",
        "split": "test",
        "procedural_maps_per_level": 30,
        "ood_ca_maps_per_level": 30,
        "n_models": len(reports),
        "n_groups": 0,
        "groups": group_seed_results(reports),
    }
    summary["n_groups"] = len(summary["groups"])
    summary_path = target / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge all benchmark subdirectories into final_unified_benchmark")
    ap.add_argument("--evals-dir", type=Path, default=EVALS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    summary = merge_benchmarks(args.evals_dir, args.out_dir)
    print(f"Merged {summary['n_models']} model evaluations across {summary['n_groups']} groups.")


if __name__ == "__main__":
    main()
