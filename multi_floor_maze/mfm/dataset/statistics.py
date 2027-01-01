"""Summaries of static difficulty metrics per level and split.

python -m mfm.dataset.statistics --dataset maze_v1
"""

import argparse
import statistics as st
from collections import defaultdict

_METRICS = (
    "shortest_path_length",
    "solution_length",
    "walkable_ratio",
    "dead_end_count",
    "branch_count",
    "required_doors",
    "floor_transitions",
    "trap_density",
)


def _describe(values):
    return {
        "min": min(values),
        "mean": round(st.fmean(values), 4),
        "max": max(values),
    }


def summarize(scenarios, splits):
    """Return {"levels": {level: {...}}, "splits": {split: {level: count}}}."""
    split_of = {sid: name for name, ids in splits.items() for sid in ids}
    by_level = defaultdict(list)
    for scenario in scenarios:
        by_level[scenario.level].append(scenario)
    levels = {}
    for level, items in sorted(by_level.items()):
        levels[str(level)] = {
            "count": len(items),
            "layouts": len({s.layout_id for s in items}),
            **{
                key: _describe([s.metrics[key] for s in items])
                for key in _METRICS
                if all(key in s.metrics for s in items)
            },
        }
    counts = defaultdict(lambda: defaultdict(int))
    for scenario in scenarios:
        counts[split_of[scenario.scenario_id]][str(scenario.level)] += 1
    return {
        "levels": levels,
        "splits": {name: dict(sorted(counts[name].items())) for name in splits},
    }


def main(argv=None):
    from mfm.dataset.storage import Dataset

    parser = argparse.ArgumentParser(description="Print dataset statistics")
    parser.add_argument("--dataset", default="maze_v1")
    args = parser.parse_args(argv)
    data = Dataset(args.dataset)
    stats = data._read("statistics.json")
    header = f"{'Level':>5} {'N':>4} {'Path':>17} {'Solution':>17} {'Doors':>6} {'Stairs':>6}"
    print(header)
    for level, info in stats["levels"].items():
        p, s = info["shortest_path_length"], info["solution_length"]
        print(
            f"{level:>5} {info['count']:>4} "
            f"{p['min']:>4}/{p['mean']:>6.1f}/{p['max']:>4} "
            f"{s['min']:>4}/{s['mean']:>6.1f}/{s['max']:>4} "
            f"{info['required_doors']['mean']:>6.1f} "
            f"{info['floor_transitions']['mean']:>6.1f}"
        )
    for name, counts in stats["splits"].items():
        print(f"{name:>10}: {sum(counts.values())} {counts}")


if __name__ == "__main__":
    main()
