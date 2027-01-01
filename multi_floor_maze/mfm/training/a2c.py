"""Standalone A2C baseline.

python -m mfm.training.a2c                     # procedural maps
python -m mfm.training.a2c --dataset maze_v1   # stored, verified maps
"""

from mfm.training.trainer import baseline_main

if __name__ == "__main__":
    baseline_main("a2c")
