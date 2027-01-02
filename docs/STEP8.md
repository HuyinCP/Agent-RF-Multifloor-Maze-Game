# Step 8 — Fixed Single-Map Diagnostics

Each diagnostic run initializes a fresh policy and repeats a single scenario from the `maze_v1` training split. Both encoders receive identical observations, rewards, and interaction budgets, sharing a 128-dimensional output feature vector and actor–critic MLP head.

| Encoder | CNN Output Before Vector Fusion | Policy Parameters |
|---|---:|---:|
| `global` | 64 features after `1×1` pooling | 95,083 |
| `spatial` | 576 features after `3×3` pooling | 160,619 |

The two encoders differ by 65,536 parameters in the fusion layer, so comparisons account for both spatial preservation and parameter count.

## Paired Evaluation Setup

| Scenario | Stored Solution | Step Budget / Run | Algorithms & Seeds |
|---|---:|---:|---|
| `L01_S0000` | 5 steps | 30,720 | PPO and A2C, seed 0 |
| `L05_S0000` | 17 steps | 153,600 | PPO and A2C, seeds 0 and 1 |
| `L07_S0002` | 35 steps | 153,600 | PPO and A2C, seed 0 |
| `L09_S0000` | 106 steps | 153,600 | PPO seed 0; A2C seeds 0 and 1 |

Each run executes on CPU with 4 fixed environments. Every 5,120 training steps, the policy runs 3 deterministic evaluation episodes on the same scenario. `solved_at` records the first checkpoint achieving 3 consecutive winning evaluations. Runs continue for the full budget so final checkpoints can also be compared directly.

Example paired PPO run for Level 7 from `multi_floor_maze/`:

```bash
for encoder in global spatial; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        .venv/bin/python -m mfm.training.single_map \
        --dataset maze_v1 --scenario L07_S0002 --algo ppo --seed 0 \
        --extractor "$encoder" --timesteps 153600 --full-budget \
        --eval-every 5120 --eval-episodes 3 --output-dir outputs/single_map/step8
done
```

Each output folder stores checkpoints and a JSON summary logging win/death/timeout rates, returns, episode length, visited tiles, keys collected, doors opened, floor transitions, and stationary-step ratio.

## Results

All 22 paired runs completed. The table counts runs whose final checkpoint won all 3 deterministic evaluation episodes.

| Scenario | `global` | `spatial` |
|---|---:|---:|
| `L01_S0000` | 2/2 | 2/2 |
| `L05_S0000` | 3/4 | 0/4 |
| `L07_S0002` | 0/2 | 0/2 |
| `L09_S0000` | 0/3 | 0/3 |

On Level 5, PPO `global` solved 1/2 seeds and A2C `global` solved 2/2 seeds, completing in 15, 15, and 17 steps. On Levels 7 and 9, final checkpoints visited only 7–14 tiles, opened 0 doors, and made 0 floor transitions; stochastic sampling from those checkpoints also yielded 0/80 wins on Level 7 and 0/120 wins on Level 9.

Two targeted ablations isolated the root cause:

- **Supervised replay of stored solutions.** Training via supervised cross-entropy on the 35 observation–action pairs in Level 7 and 106 pairs in Level 9 allowed both encoders to replay the scenario to victory, confirming both networks have sufficient representational capacity once target actions are known.
- **Enemy-free Level 7 control.** Re-running A2C seed 0 on an in-memory copy of `L07_S0002` with identical layout, items, rewards, and step budget—but enemies removed—yielded a temporary 30% rolling training win rate for `global` (still 0/3 deterministically at final) and increased `spatial` exploration from 8 to 27 tiles (still 0/3 wins).

`global` was kept as the initial baseline for the subsequent diagnostic pass, focusing next on reward shaping (fixing the Dash approach-reward clip and calibrating `timeout = -5.0`), exploration, and spatial coordinate representations (`CoordSpatial`).
