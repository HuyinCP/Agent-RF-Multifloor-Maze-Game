# Map Generation, Dataset Pipeline, and MazeEnv Integration

This document describes the 7-stage pipeline: game rules → map generation → validator & solver → dataset storage → map viewer → `maze_v1` dataset → `MazeEnv` integration. Run all commands from `multi_floor_maze/`.

```text
config/curriculum.py ──► generation/ (BSP, locks, items, enemies)
                              │
                              ▼
          validation/maps.py  validate() + analyze()   (static checks)
          solvers/state_space.py  BFS (pos, keys, doors)
          solvers/replay.py  replay inside MazeEnv     (dynamic check)
                              │
                              ▼
          dataset/builder.py ─► datasets/maze_v1/  (JSON + checksums)
                              │
             ┌────────────────┼──────────────────┐
             ▼                ▼                  ▼
   demo/map_viewer.py   MazeEnv(dataset=…)   evaluation/evaluator.py
```

## 1. Game Rules and Schema

- [env/rules.py](../multi_floor_maze/mfm/env/rules.py): defines `RULES_VERSION` and the shared `outcome()` helper used by both the environment and solution replay. Any rule change affecting stored solutions must bump `RULES_VERSION`; older datasets are then rejected on load.
- [dataset/schema.py](../multi_floor_maze/mfm/dataset/schema.py): `Scenario` is a complete snapshot of initial episode state—terrain grids, items, enemy spawn positions and patrol routes, level configuration, difficulty metrics, and a verified **witness solution** (`solution`). Coordinates are always `(x, y, floor)`, and grid arrays are indexed as `[floor][y, x]`.
- `layout_id` is the SHA-256 digest of static terrain (walls, floors, stairs), ignoring item placements. Scenarios sharing the same `layout_id` are always assigned to the same split.

## 2–3. Map Generation, Validation, and Solver

| Stage | Module | Output |
|---|---|---|
| Generation | `generation/generator.py` | Multi-floor BSP map from RNG seed |
| Enemies | `generation/enemies.py` | Seeded enemy placements and serializable patrol routes |
| Static checks | `validation/maps.py` `validate()` | Item counts, paired stairs, connectivity, mandatory doors, step-budget feasibility |
| Difficulty metrics | `validation/maps.py` `analyze()` | Shortest path length, dead ends, branching factor, required doors, floor changes, trap density |
| Solver | `solvers/state_space.py` | Exact BFS over `(position, collected_keys, opened_doors)` |
| Dynamic verification | `solvers/replay.py` | Replays the route in `MazeEnv` with live traps and enemies; tries trap-avoiding routes first, then shortest routes, shooting adjacent enemies if needed |

A scenario is admitted only when **replaying its witness solution inside `MazeEnv` ends in a win**, guaranteeing every dataset scenario is solvable.

## 4. Dataset Storage and Loading

```text
datasets/maze_v1/
├── manifest.json            # schema/rules version, counts, SHA-256 checksums for every file
├── generation_config.json   # seed, generator metadata, per-level configs
├── build_report.json        # seeds attempted and rejection reasons
├── statistics.json          # summary metrics per level and split
├── layouts/level_XX.json    # static terrain, one layout per line
├── scenarios/level_XX.json  # items, enemies, metrics, solutions, one scenario per line
└── splits/{train,validation,test}.json
```

- [dataset/storage.py](../multi_floor_maze/mfm/dataset/storage.py) (`Dataset`): loads scenarios, verifies checksums, and exposes `ids(split, level)` and `load(scenario_id)`.
- [dataset/splitter.py](../multi_floor_maze/mfm/dataset/splitter.py): groups by `layout_id`, stratifies by path length, and partitions roughly 80/10/10 per level.
- [dataset/sampling.py](../multi_floor_maze/mfm/dataset/sampling.py) (`ScenarioSource`): seeded shuffling for `train`, deterministic sequential iteration for `validation` and `test`.

## 5. Interactive Map Viewer

```shell
python -m streamlit run mfm/demo/map_viewer.py
```

Select dataset, split, level, and scenario; inspect all floors side by side, overlay the solver path, step through the solution replay, and re-run validation checks.

## 6. The `maze_v1` Dataset

```shell
python -m mfm.dataset.builder --version maze_v1 --levels 1-9 --per-level 100   # ~1 min
python -m mfm.dataset.validate --dataset maze_v1                              # verify integrity
python -m mfm.dataset.statistics --dataset maze_v1
```

- 900 scenarios across 100 distinct layouts per level: 720 train, 90 validation, and 90 test (10 per level).
- Deterministic build: running with the same `--seed` yields byte-identical files (verified via checksums).
- ~1.2 MB total, committed with the repository. Use `--force` to overwrite an existing version, or create a new version (`maze_v2`) when changing rules or generation.

## 7. Using Datasets in MazeEnv, Training, and Evaluation

```python
from mfm.env import MazeEnv

env = MazeEnv(dataset="maze_v1", split="train", level=5)     # sample from train split
env = MazeEnv(dataset="maze_v1", scenario_id="L09_S0003")    # pin a specific scenario
env.reset(options={"scenario_id": "L05_S0010"})              # select a scenario in split
```

- In dataset mode, level configuration comes from the scenario; only `rewards` may be overridden. External `map_data` cannot bypass the split boundary.
- Step `info` includes `scenario_id`, `split`, and `outcome` for reproducing failures.
- Training on a dataset: `python -m mfm.training.ppo --dataset maze_v1` trains on `train` and evaluates progress on `validation`.
- Evaluation: `evaluation.evaluator.evaluate_scenarios(model, "maze_v1", split="test", level=9)` evaluates every test scenario exactly once.
- Omitting `--dataset` preserves procedural mode, generating a fresh map on every reset.
