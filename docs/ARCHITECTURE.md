# Multi-Floor Maze Codebase Guide

Run Python commands from [multi_floor_maze](../multi_floor_maze/). All application code lives inside the [mfm](../multi_floor_maze/mfm/) package; paths in the table below are relative to this package.

## Tracing an Episode

1. Open [config/curriculum.py](../multi_floor_maze/mfm/config/curriculum.py) and compare Level 1 with Level 9. Each level specifies grid dimensions, number of floors, resources, enemies, key–door locks, and step budget.
2. Read `MazeEnv.reset` in [env/maze_env.py](../multi_floor_maze/mfm/env/maze_env.py). It loads a scenario from a dataset (`MazeEnv(dataset="maze_v1")`), from `options["scenario"]` / `options["map_data"]`, or via [ProceduralMapGenerator](../multi_floor_maze/mfm/generation/generator.py), then initializes the agent, enemies, and game mechanics. See [DATASET.md](DATASET.md) for the full map generation → dataset → environment pipeline.
3. Follow `MazeEnv.step` in the same file. Each step resolves the chosen action, updates exploration and BFS distance shaping, advances projectiles and enemies, and evaluates termination conditions. Reward weights live in [config/rewards.py](../multi_floor_maze/mfm/config/rewards.py).
4. Inspect [env/observation.py](../multi_floor_maze/mfm/env/observation.py) for the visual tensor and state vector construction, and [env/navigation.py](../multi_floor_maze/mfm/env/navigation.py) for dynamic subgoal selection and BFS shortest-path distance.

The public interface exposes `from mfm.env import MazeEnv, CURRICULUM, Tile, ProceduralMapGenerator`. Internal modules can also be imported directly from their defining files.

## Where to Make Changes

| Component | Module | Responsibility |
|---|---|---|
| Terrain | `generation/bsp.py`, `generation/cellular_automata.py` | Room partitioning, corridor carving, and OOD cave generation |
| Keys & doors | `generation/locks.py` | Open tile search, choke points, and key placement |
| Map validation | `validation/maps.py` | Static integrity checks and difficulty metrics (`generation/validation.py` retains legacy notebook helpers) |
| Solver | `solvers/` | Key/door/floor state-space BFS and `MazeEnv` solution replay |
| Dataset | `dataset/` | Schema, deterministic builder, checksummed I/O, splitting, sampling, and statistics |
| Entities | `entities/` | Agent state, three enemy archetypes, and projectiles |
| Mechanics | `mechanics/` | Ballistics/collision handling and stealth/noise propagation |
| Models | `models/extractors.py`, `models/advanced_extractors.py`, `models/builders.py` | Visual–vector encoders, planning/hyperspherical backbones, and policy construction |
| Checkpoints | `models/checkpoints.py`, `models/organize_checkpoints.py` | Run resolution, `best` symlinks, and unified model loading |
| Interactive UI | `demo/` | CLI and Streamlit apps for custom maps; `demo/map_viewer.py` for inspecting datasets |
| Rendering | `rendering/` | Frame rendering, GIF capture, map figures, and formula assets |

The generator draws layout geometry, items, and enemy spawns (`generation/enemies.py`) from the same RNG seed, so a single seed deterministically fixes the entire initial scenario for dataset storage.

## Training and Evaluation

From `multi_floor_maze/`, `python -m mfm.training.ppo`, `python -m mfm.training.a2c`, and `python -m mfm.training.experiments` all enter [training/trainer.py](../multi_floor_maze/mfm/training/trainer.py). Advanced research trainers live in `training/research_lab.py`, `training/bc_rl.py`, `training/sota_rl.py`, `training/pqn_btr.py`, and `training/action_risk.py` (see [CHECKPOINTS.md](CHECKPOINTS.md)).

- `config/training.py` sets the curriculum schedule, step budgets, and mastery thresholds; `config/experiments.py` defines the five baseline experiment configs.
- `training/env_factory.py` constructs vectorized environments and reward normalization; `training/callbacks.py` aggregates training logs.
- `evaluation/evaluator.py` evaluates progress using seeds starting at 9000. Standalone A2C receives up to 200,000 extra steps if below threshold; standalone PPO and baseline experiments receive up to 200,000 extra steps capped by the current level budget.
- `evaluation/experiments.py` evaluates 100 maps per level starting from seed 20000 by default and writes per-level JSON summaries (returns, win rates, steps, and termination causes).
- `evaluation/benchmark.py` runs unified multi-suite evaluation (`maze_v1:test`, unseen BSP, and OOD cellular automata caves).

## Outputs and Notebooks

[paths.py](../multi_floor_maze/mfm/paths.py) resolves all file locations relative to the package root. Generated checkpoints, evaluation JSONs, GIFs, and map renders are stored under `multi_floor_maze/outputs/` (gitignored). Checked-in documentation figures live under `docs/figures/`.

Two [Jupyter notebooks](../notebooks/) explore map generation and ALP-GMM curriculum learning and can be launched from the repo root, `notebooks/`, or `multi_floor_maze/`. On Kaggle, copy the `mfm/` package into `/kaggle/working/`. The Zeppelin notebook maintains a separate UI layout; see [ZEPPELIN_STRUCTURE.md](ZEPPELIN_STRUCTURE.md) to match evaluation JSON outputs.
