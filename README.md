# Multi-Floor Maze: Reinforcement Learning in a Multi-Level Environment

The agent starts on one floor of a procedurally generated maze and must reach a goal that may be located on another floor. Each map contains rooms, corridors, stairs, locked doors, keys, traps, items, and enemies. The agent must learn to navigate, explore, and survive before the episode reaches its step limit.

## Project layout

- [Architecture and reading guide (Vietnamese)](docs/ARCHITECTURE.md)
- [Map generation → dataset → environment pipeline (Vietnamese)](docs/DATASET.md) and the verified dataset [`datasets/maze_v1`](datasets/maze_v1/)
- [Final experiment report — Steps 8–12 & M1–M13 benchmark (Vietnamese)](docs/EXPERIMENT_REPORT.md) and [20-paper literature survey](docs/LITERATURE_AND_METHODS.md)
- [Game environment](multi_floor_maze/mfm/env/) and [map generation](multi_floor_maze/mfm/generation/)
- [Level and experiment settings](multi_floor_maze/mfm/config/), [models](multi_floor_maze/mfm/models/), [training](multi_floor_maze/mfm/training/) and [evaluation](multi_floor_maze/mfm/evaluation/)
- [Research notebooks](notebooks/) and [Zeppelin guide](docs/ZEPPELIN_STRUCTURE.md)

## Demo: Agent Playing the Master Level

The A2C agent (`exp2_a2c`) plays level 9 on three maps generated from different seeds.

**Seed 42**

![A2C agent completes the Master level with seed 42](assets/demos/exp2_a2c_L9_Master_seed42_WIN.gif)

**Seed 142**

![A2C agent completes the Master level with seed 142](assets/demos/exp2_a2c_L9_Master_seed142_WIN.gif)

**Seed 242**

![A2C agent completes the Master level with seed 242](assets/demos/exp2_a2c_L9_Master_seed242_WIN.gif)

## 1. Problem and Environment Definition

The game is implemented as [`MazeEnv`](multi_floor_maze/mfm/env/maze_env.py) using the Gymnasium API. It can be treated as a partially observable problem. The true state `s_t` contains the complete multi-floor map, the agent's position and resources, enemies, projectiles, and visited cells. The policy receives only the current observation `o_t`. The actor samples an action from `πθ(a | o_t)`, after which the environment transitions to `s_(t+1)` and returns reward `r_t`.

The objective is to maximize the expected discounted return:

![RL objective: expected discounted return with gamma equal to 0.99](assets/formulas/objective.png)

Calling `reset(seed=...)` generates a map with Binary Space Partitioning, connects rooms with corridors, and places the game entities. Calling `step(action)` returns `(observation, reward, terminated, truncated, info)`. The goal, death, and the in-game step limit are terminal outcomes. Exceeding the budget without reaching the goal is recorded as a loss (`info["outcome"] == "timeout"`, `terminated=True`, `truncated=False`). The nine configurations in `CURRICULUM` increase in difficulty from a **7x7 single-floor map** to a **13x13 three-floor map**. A custom `config` can change the map size, floor count, traps, items, enemies, and locks.

Example from the `multi_floor_maze` directory:

```python
from mfm.env import CURRICULUM, MazeEnv

env = MazeEnv(config=CURRICULUM[1])
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(3)  # move right
```

### Observation Space

The actor receives a Gymnasium `Dict` observation:

| Component | Default shape | Description |
|---|---:|---|
| `visual` | `(16, 9, 9)` | A 9x9 window centered on the agent. Its 16 binary channels represent walls, traps, doors, upward and downward stairs, the goal, keys, health packs, ammo packs, the agent, patrol enemies, chasers, snipers, projectiles, lasers, and visited cells. |
| `vector` | `(15,)` | Health, ammo, stamina, key status, noise, current floor, the `x/y` direction to the current subgoal, target-floor direction, last movement direction `dx/dy`, remaining time, local exploration density, stair status, and proximity to the nearest enemy. |

The 16 channels of `visual` are:

| Channel | Feature | Channel | Feature |
|---:|---|---:|---|
| `0` | Wall | `8` | Ammo pack |
| `1` | Trap | `9` | Agent |
| `2` | Door | `10` | Patrol enemy |
| `3` | Stair up | `11` | Chaser enemy |
| `4` | Stair down | `12` | Sniper enemy |
| `5` | Goal | `13` | Projectile |
| `6` | Key | `14` | Laser |
| `7` | Health pack | `15` | Visited cell |

Each channel is a separate 9x9 binary map. A value of `1` means that the corresponding feature is present at that position, while `0` means it is absent.

All `vector` values are normalized to `[-1, 1]`. When the agent does not have a key, the current subgoal is a key; otherwise it is the final goal. The `visual` window depends on `view_radius`, which defaults to 4, so the actor does not receive the full map at each step.

### Action Space

`action_space = Discrete(10)`, so the actor outputs one integer from 0 to 9.

| ID | Action | Effect |
|---:|---|---|
| `0` / `1` | Move up / down | Move one cell unless blocked by a wall. |
| `2` / `3` | Move left / right | Entering a door consumes one key and opens it when a key is available. |
| `4` / `5` | Shoot up / down | Consume one round of ammo and generate noise. |
| `6` / `7` | Shoot left / right | A projectile can damage an enemy. |
| `8` | Dash | Move up to two cells in the last movement direction, consume one stamina point, and generate noise. |
| `9` | Use stairs | Change floors only while standing on a valid stair cell. |

### Reward and Episode Termination

Rewards are accumulated from all events that occur during a step. The main default values are:

| Event | Reward |
|---|---:|
| Reach the goal / die | `+25` / `-18` |
| Collect a key / open a door | `+2.5` / `+3.5` |
| Defeat an enemy / take damage / trigger a trap | `+1.25` / `-2` / `-2.5` |
| Explore a new cell / visit a new floor | `+0.05` / `+0.75` |
| Take a step / hit a wall or use an invalid action | `-0.02` / `-0.12` |

The environment also rewards health and ammo pickups and applies a small shooting penalty. The approach reward compares reachable BFS distances to the same subgoal, with consumable keys and persistent opened doors. A subgoal switch contributes zero approach reward.

![Approach reward based on the change in BFS distance](assets/formulas/approach_reward.png)

Moving closer to the target adds reward, while moving farther away subtracts reward. All coefficients can be overridden through `config["rewards"]` in `MazeEnv`.

## 2. Policy and RL Algorithms

The two training algorithms are **PPO** and **A2C** from Stable-Baselines3. Both use `MultiInputPolicy`. A two-layer CNN processes `visual`, while an MLP processes `vector`. Their outputs are fused into a 128-dimensional feature vector. The **actor** produces a probability distribution over the 10 actions, and the **critic** estimates `Vφ(o_t)`, the expected future return from the current observation.

### Role of the CNN

The CNN is a feature extractor for the local map observation, not a separate RL algorithm. In [`SmallDictExtractor`](multi_floor_maze/mfm/models/extractors.py), the `visual` tensor passes through two `3x3` convolutional layers with ReLU activations. The channel sequence is `16 -> 32 -> 64`. `AdaptiveAvgPool2d(1)` then compresses the result into 64 visual features. This lets the network detect local patterns involving corridors, walls, doors, items, and nearby enemies.

In parallel, an MLP transforms the 15-value `vector` input into 64 state features. The visual and state features are concatenated and passed through a fusion layer to produce 128 features for the actor and critic. PPO and A2C learn the weights of the CNN, MLP, actor, and critic jointly from game rewards. The map images do not require supervised labels.

Both algorithms use Generalized Advantage Estimation (GAE) to estimate whether an action performed better or worse than the critic expected:

![GAE TD error and advantage with lambda equal to 0.95](assets/formulas/gae.png)

**PPO** updates the actor while limiting how much the policy can change after each rollout. The ratio `ρ_t(θ)` compares the probability of the selected action under the new and old policies:

![PPO probability ratio between the new and old policies](assets/formulas/ppo_ratio.png)

The PPO clipped surrogate objective is:

![PPO clipped surrogate objective with epsilon equal to 0.2](assets/formulas/ppo_clip.png)

[PPO](multi_floor_maze/mfm/models/builders.py) uses a learning rate of `3e-4`, a rollout length of `256` steps per environment, minibatches of `128`, and `4` update epochs. The critic learns through the value error, while entropy encourages exploration (`ent_coef=0.01`, `vf_coef=0.5`).

**A2C** uses the same actor-critic structure and advantage estimate, but updates directly from short rollouts without PPO's clipped probability ratio. Its actor loss is:

![A2C actor loss](assets/formulas/a2c_actor.png)

[A2C](multi_floor_maze/mfm/models/builders.py) uses a learning rate of `7e-4`, a rollout length of `16` steps per environment, `gamma=0.99`, `lambda=0.95`, `ent_coef=0.01`, and `vf_coef=0.5`. In both algorithms, the critic is optimized with the actor and the gradient norm is clipped to `0.5`.

The total training loss also includes the critic prediction error and policy entropy:

![Total loss containing the actor, critic, and entropy terms](assets/formulas/total_loss.png)

Here, `L_actor` is the negative PPO objective or the A2C actor loss shown above. `G_hat_t` is the value target estimated from the rollout. The entropy term encourages the policy to continue exploring different actions.

The formula images are stored in `assets/formulas/` and generated from LaTeX. To regenerate them after editing [`formulas.py`](multi_floor_maze/mfm/rendering/formulas.py), install `pdflatex` through MiKTeX or TeX Live, along with Pillow and PyMuPDF (`pip install pillow pymupdf`). Then run `python -m mfm.rendering.formulas` from the `multi_floor_maze` directory.

## 3. Installation and Training

Python 3.10 or later is recommended. From the repository root on Windows PowerShell:

```powershell
cd multi_floor_maze
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, use `source .venv/bin/activate` to activate the virtual environment. Run the following commands from `multi_floor_maze`:

```powershell
python -m mfm.training.ppo   # PPO, saves outputs/ppo_final.zip
python -m mfm.training.a2c   # A2C, saves outputs/a2c_final.zip
python -m mfm.training.ppo --dataset maze_v1   # train on stored maps, validate on its validation split
```

Training uses four `DummyVecEnv` environments, normalizes rewards with `VecNormalize`, and progresses through the nine levels in [`CURRICULUM`](multi_floor_maze/mfm/config/curriculum.py). Each level has a budget of 100,000 to 800,000 steps and a target win rate. PPO and A2C use the same per-stage budget rounded up to a shared rollout boundary. Validation runs midway and at the end. The best checkpoint advances on meeting mastery. A failed stage stops the run. Each run writes a unique directory in `multi_floor_maze/outputs/` with a summary, per-episode JSONL, best/last weights and matching VecNormalize statistics. For example, use `python -m mfm.training.ppo --dataset maze_v1 --device cuda --seed 0`.

To produce a checkpoint for the evaluation script and Streamlit interface, train and evaluate an experiment:

```powershell
python -m mfm.training.experiments --only exp2_a2c
python -m mfm.evaluation.experiments --only exp2_a2c --n-maps 100
```

The standalone baselines use CPU. The experiment runner defaults to CUDA. For CPU experiments, set `EXPERIMENT_DEVICE = "cpu"` in [training settings](multi_floor_maze/mfm/config/training.py).

## 4. Map dataset

Maps can be generated once, verified, and stored as a versioned dataset. Every stored scenario passes static validation and includes an action sequence that wins when replayed in `MazeEnv`, including traps and enemies.

```shell
python -m mfm.dataset.builder --version maze_v1 --levels 1-9 --per-level 100
python -m mfm.dataset.validate --dataset maze_v1
python -m mfm.dataset.statistics --dataset maze_v1
python -m streamlit run mfm/demo/map_viewer.py
```

`maze_v1` holds 900 scenarios (100 distinct layouts per level, split 720/90/90 by layout). Use `MazeEnv(dataset="maze_v1", split="train", level=5)` or `MazeEnv(dataset="maze_v1", scenario_id="L09_S0003")`. See [DATASET.md](docs/DATASET.md).

## 5. Demos and checks

Run these commands from `multi_floor_maze/`. The demo commands use the experiment checkpoint above. The Streamlit interface also opens without checkpoints and shows an empty model list.

```shell
python -m streamlit run mfm/demo/app.py
python -m mfm.demo.play --model exp2_a2c --width 11 --height 11 --n-floors 2
python -m mfm.rendering.gifs --exp exp2_a2c --level 9 --seed 42
python -m mfm.rendering.maps
```

Generated GIFs go to `outputs/demos/`, level previews to `outputs/level_maps/`, and evaluation JSON to `outputs/evals/`. The examples embedded in this README live separately in `assets/`.

To check package imports, configuration and paths without training or running episodes, use the following command.

```shell
python -m unittest discover -s tests
```
