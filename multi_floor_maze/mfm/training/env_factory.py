"""Build vectorized environments with reward normalization.

Without ``dataset`` each reset generates a fresh procedural map (original
behaviour). With ``dataset`` the environments sample stored scenarios of one
level and split, so every map has a verified winning replay.
"""

import copy

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mfm.config.training import N_ENVS
from mfm.env import MazeEnv


def make_env(level_config, seed=None, dataset=None, level=None, split="train"):
    def _init():
        if dataset is None:
            env = MazeEnv(config=copy.deepcopy(level_config))
        else:
            env = MazeEnv(dataset=dataset, split=split, level=level)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def make_vec_env(
    level_config, n_envs=N_ENVS, normalize=True, dataset=None, level=None, split="train"
):
    envs = DummyVecEnv(
        [
            make_env(
                level_config, seed=i * 1000, dataset=dataset, level=level, split=split
            )
            for i in range(n_envs)
        ]
    )
    if normalize:
        envs = VecNormalize(
            envs, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99
        )
    return envs
