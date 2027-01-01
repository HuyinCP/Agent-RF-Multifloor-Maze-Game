"""Deterministic sampling scoped to a single environment and split."""

import random

from mfm.dataset.storage import Dataset


class ScenarioSource:
    def __init__(
        self, dataset, split=None, level=None, scenario_id=None, max_per_level=None
    ):
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.split = split
        self.level = level
        self.fixed_id = scenario_id
        if scenario_id is not None and split is None:
            self.split = self.dataset.split_of(scenario_id)
        pool = self.dataset.ids(split=self.split, level=level)
        if max_per_level is not None and scenario_id is None:
            if max_per_level < 1:
                raise ValueError("max_per_level must be >= 1")
            by_level = {}
            for sid in pool:
                lvl = sid.split("_", 1)[0]
                by_level.setdefault(lvl, []).append(sid)
            pool = [
                sid
                for lvl in sorted(by_level)
                for sid in by_level[lvl][:max_per_level]
            ]
        self.pool = pool
        if not self.pool:
            raise ValueError(f"Empty dataset selection: {self.split}, level {level}")
        if scenario_id is not None and scenario_id not in self.pool:
            raise ValueError(
                f"Scenario outside requested split or level: {scenario_id}"
            )
        self.pending = []
        self.rng = random.Random()

    def next(self, seed=None, scenario_id=None):
        if seed is not None:
            self.rng.seed(int(seed))
            self.pending.clear()
        if scenario_id is not None and (
            scenario_id not in self.pool or self.fixed_id not in (None, scenario_id)
        ):
            raise ValueError("Cannot select a scenario outside this source")
        sid = scenario_id or self.fixed_id
        if sid is None:
            if not self.pending:
                self.pending = self.pool.copy()
                if self.split == "train":
                    self.rng.shuffle(self.pending)
                else:
                    self.pending.reverse()
            sid = self.pending.pop()
        return self.dataset.load(sid)
