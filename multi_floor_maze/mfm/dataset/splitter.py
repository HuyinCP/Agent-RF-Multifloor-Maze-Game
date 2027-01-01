"""Split by complete terrain, stratifying on static path length within levels."""

import random
from collections import defaultdict

from mfm.dataset.schema import SPLITS


def split_scenarios(scenarios, seed):
    """Assign intact layout groups, including variants across levels, to one split."""
    groups = defaultdict(list)
    for scenario in scenarios:
        groups[scenario.layout_id].append(scenario)
    by_level = defaultdict(list)
    for variants in groups.values():
        by_level[variants[0].level].append(variants)
    result = {name: [] for name in SPLITS}
    for level, entries in sorted(by_level.items()):
        rng = random.Random(f"{seed}:{level}")
        rng.shuffle(entries)
        entries.sort(key=lambda v: v[0].metrics["shortest_path_length"])
        # One validation and one test layout per decile-sized batch, even for small pilots.
        n = len(entries)
        holdout = max(1, round(n / 10)) if n >= 3 else 0
        for i in range(holdout or 1):
            chunk = (
                entries[i * n // holdout : (i + 1) * n // holdout]
                if holdout
                else entries
            )
            rng.shuffle(chunk)
            for j, variants in enumerate(chunk):
                split = ("validation", "test")[j] if holdout and j < 2 else "train"
                result[split].extend(s.scenario_id for s in variants)
    for ids in result.values():
        ids.sort()
    return result
