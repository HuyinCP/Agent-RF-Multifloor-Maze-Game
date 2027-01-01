"""Shared curriculum schedule and per-run training options."""

from dataclasses import dataclass

N_ENVS = 4
PPO_ROLLOUT_STEPS = 256
A2C_ROLLOUT_STEPS = 16
LOG_INTERVAL = 10_000
EXPERIMENT_DEVICE = "cuda"


@dataclass(frozen=True)
class TrainingRun:
    """Policy and dataset options for a training run."""

    algorithm: str
    device: str = "cpu"
    gamma: float = 0.99
    ent_coef: float = 0.01
    features_dim: int = 128
    # Retained for older callers. Both algorithms now use fixed, equal budgets.
    fixed_retry: bool = False
    save_after_evaluation: bool = False
    # None keeps on-the-fly procedural maps; a name such as "maze_v1" trains on
    # its train split and runs mastery checks on its validation split.
    dataset: str | None = None
    extractor: str = "global"
    seed: int | None = None
    max_train_per_level: int | None = None


CURRICULUM_PLAN = [
    {"level": 1, "timesteps": 100_000, "mastery": 0.70},
    {"level": 2, "timesteps": 150_000, "mastery": 0.60},
    {"level": 3, "timesteps": 200_000, "mastery": 0.50},
    {"level": 4, "timesteps": 300_000, "mastery": 0.40},
    {"level": 5, "timesteps": 300_000, "mastery": 0.35},
    {"level": 6, "timesteps": 400_000, "mastery": 0.30},
    {"level": 7, "timesteps": 500_000, "mastery": 0.25},
    {"level": 8, "timesteps": 600_000, "mastery": 0.20},
    {"level": 9, "timesteps": 800_000, "mastery": 0.15},
]
