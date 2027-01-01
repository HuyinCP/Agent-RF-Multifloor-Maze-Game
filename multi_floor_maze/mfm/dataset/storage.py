"""JSON storage grouped by level, with checksummed files and isolated episodes."""

import hashlib
import json
from pathlib import Path

from mfm.dataset.schema import (
    SCHEMA_VERSION,
    SPLITS,
    Scenario,
    layout_id,
    restore,
    separate,
)
from mfm.env.rules import RULES_VERSION
from mfm.paths import DATASETS_DIR


def dataset_path(value):
    """A single string names a repository dataset. A Path is used as supplied."""
    if isinstance(value, str) and Path(value).name == value and value not in ("", ".."):
        return DATASETS_DIR / value
    return Path(value)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def write_level(path, level, scenarios):
    """Keep only one static terrain per layout. Rows contain sparse object overlays."""
    layouts = {}
    records = {}
    for scenario in scenarios:
        terrain, objects = separate(scenario.map_data)
        if layout_id(terrain) != scenario.layout_id:
            raise ValueError("Layout changed while building")
        layouts[scenario.layout_id] = terrain
        record = scenario.to_dict()
        md = record.pop("map_data")
        for key in ("config", "schema_version", "rules_version"):
            del record[key]
        record.update(start=md["start"], goal=md["goal"], objects=objects)
        records[scenario.scenario_id] = record
    for folder, data in (("layouts", layouts), ("scenarios", records)):
        dest = path / folder / f"level_{level:02d}.json"
        dest.parent.mkdir(exist_ok=True)
        # One record per line, to keep diffs small.
        rows = (
            json.dumps(key)
            + ": "
            + json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for key, value in sorted(data.items())
        )
        dest.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")


def checksums(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }


class Dataset:
    """Read one version. Parsed JSON is cached per level, writable state never is."""

    def __init__(self, path="maze_v1"):
        self.path = dataset_path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_bytes())
        if (
            self.manifest["schema_version"] != SCHEMA_VERSION
            or self.manifest["rules_version"] != RULES_VERSION
        ):
            raise ValueError("Incompatible dataset schema or game rules")
        self.config = self._read("generation_config.json")
        self._splits = {name: self._read(f"splits/{name}.json") for name in SPLITS}
        self._levels = {}
        self._index = {}
        for split, ids in self._splits.items():
            for sid in ids:
                if sid in self._index:
                    raise ValueError(f"Duplicate scenario ID {sid}")
                self._index[sid] = split
        if len(self._index) != self.manifest["scenario_count"]:
            raise ValueError("Split size differs from manifest")

    def _read(self, name):
        data = (self.path / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.manifest["checksums"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
        return json.loads(data)

    def ids(self, split=None, level=None):
        if split is not None and split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        ids = self._index if split is None else self._splits[split]
        return sorted(
            sid for sid in ids if level is None or sid.startswith(f"L{level:02d}_")
        )

    def split_of(self, sid):
        return self._index[sid]

    def records(self, level):
        if level not in self._levels:
            self._levels[level] = (
                self._read(f"layouts/level_{level:02d}.json"),
                self._read(f"scenarios/level_{level:02d}.json"),
            )
        return self._levels[level]

    def load(self, scenario_id):
        if scenario_id not in self._index:
            raise KeyError(f"Unknown scenario: {scenario_id}")
        level = int(scenario_id.split("_")[0][1:])
        layouts, records = self.records(level)
        record = records[scenario_id]
        terrain = layouts[record["layout_id"]]
        if (
            record["scenario_id"] != scenario_id
            or record["level"] != level
            or layout_id(terrain) != record["layout_id"]
        ):
            raise ValueError(f"Inconsistent record: {scenario_id}")
        md = restore(terrain, record["objects"], record["start"], record["goal"])
        return Scenario.from_parts(record, md, self.config["levels"][str(level)])
