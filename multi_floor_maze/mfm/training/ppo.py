"""Standalone PPO baseline.

python -m mfm.training.ppo                     # procedural maps
python -m mfm.training.ppo --dataset maze_v1   # stored, verified maps
"""

import argparse

from mfm.config.training import TrainingRun
from mfm.training.trainer import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the PPO baseline")
    ap.add_argument("--dataset", default=None, help="e.g. maze_v1")
    args = ap.parse_args()
    prefix = "ppo" if args.dataset is None else f"ppo_{args.dataset}"
    train(prefix, TrainingRun("ppo", save_after_evaluation=True, dataset=args.dataset))
