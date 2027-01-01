"""Re-check a stored dataset from disk, independently of the builder.

python -m mfm.dataset.validate --dataset maze_v1
"""

import argparse
from collections import Counter, defaultdict

from mfm.dataset.schema import SPLITS
from mfm.dataset.storage import Dataset
from mfm.solvers.replay import verify_replay
from mfm.validation.maps import validate


def check_dataset(dataset):
    """Return a list of problems. An empty list means the dataset is sound."""
    data = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
    problems = []
    layout_splits = defaultdict(set)
    layouts_per_level = defaultdict(Counter)
    for split in SPLITS:
        for sid in data.ids(split=split):
            try:
                scenario = data.load(sid)
                ok, reason = validate(scenario.map_data, scenario.config)
                if not ok:
                    raise ValueError(f"invalid map: {reason}")
                verify_replay(scenario)
            except (KeyError, ValueError) as exc:
                problems.append(f"{sid}: {exc}")
                continue
            layout_splits[scenario.layout_id].add(split)
            layouts_per_level[scenario.level][scenario.layout_id] += 1
    for layout, splits in layout_splits.items():
        if len(splits) > 1:
            problems.append(f"{layout} leaks across splits {sorted(splits)}")
    for level, counts in layouts_per_level.items():
        for layout, n in counts.items():
            if n > 1:
                problems.append(f"Level {level}: layout {layout} used {n} times")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a stored dataset")
    parser.add_argument("--dataset", default="maze_v1")
    args = parser.parse_args(argv)
    data = Dataset(args.dataset)
    problems = check_dataset(data)
    for problem in problems:
        print(problem)
    total = data.manifest["scenario_count"]
    print(
        f"{total - len(problems)}/{total} scenarios verified"
        if problems
        else f"OK: {total} scenarios verified, no split leakage"
    )
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
