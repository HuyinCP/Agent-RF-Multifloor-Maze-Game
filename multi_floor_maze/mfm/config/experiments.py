"""Experiment IDs and policy variants shared by training and evaluation."""

from mfm.config.training import EXPERIMENT_DEVICE, TrainingRun

EXPERIMENTS = {
    "exp1_ppo": {
        "name": "Thí nghiệm 1: PPO (mặc định)",
        "run": TrainingRun("ppo", EXPERIMENT_DEVICE),
    },
    "exp2_a2c": {
        "name": "Thí nghiệm 2: A2C",
        "run": TrainingRun("a2c", EXPERIMENT_DEVICE),
    },
    "exp3_ppo_gamma095": {
        "name": "Thí nghiệm 3: PPO gamma=0.95 (discount ngắn hơn)",
        "run": TrainingRun("ppo", EXPERIMENT_DEVICE, gamma=0.95),
    },
    "exp4_ppo_smallnet": {
        "name": "Thí nghiệm 4: PPO mạng nhỏ (features_dim=64)",
        "run": TrainingRun("ppo", EXPERIMENT_DEVICE, features_dim=64),
    },
    "exp5_ppo_ent02": {
        "name": "Thí nghiệm 5: PPO ent_coef=0.02 (khám phá nhiều hơn)",
        "run": TrainingRun("ppo", EXPERIMENT_DEVICE, ent_coef=0.02),
    },
}
