"""Standalone PPO baseline.

python -m mfm.training.ppo                     # procedural maps
python -m mfm.training.ppo --dataset maze_v1   # stored, verified maps
"""

from mfm.training.trainer import baseline_main

if __name__ == "__main__":
    baseline_main("ppo")
