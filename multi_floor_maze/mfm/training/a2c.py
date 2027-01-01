"""Standalone A2C baseline.

python -m mfm.training.a2c                     # procedural maps
python -m mfm.training.a2c --dataset maze_v1   # stored, verified maps
"""

import argparse

from mfm.config.training import TrainingRun
from mfm.training.trainer import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the A2C baseline")
    ap.add_argument("--dataset", default=None, help="e.g. maze_v1")
    args = ap.parse_args()
    prefix = "a2c" if args.dataset is None else f"a2c_{args.dataset}"
    train(prefix, TrainingRun("a2c", fixed_retry=True, dataset=args.dataset))
