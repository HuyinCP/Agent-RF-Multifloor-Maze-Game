"""Visual and vector encoders used by all policies."""

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class _DictEncoder(BaseFeaturesExtractor):
    """Fuse the local image and state vector while preserving checkpoint layer names."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int,
        channels: tuple[int, int],
    ):
        super().__init__(observation_space, features_dim)
        first, hidden = channels
        n_ch = observation_space["visual"].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_ch, first, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(first, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        vec_dim = observation_space["vector"].shape[0]
        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(nn.Linear(2 * hidden, features_dim), nn.ReLU())

    def forward(self, obs):
        vis = self.cnn(obs["visual"])
        vec = self.vec_net(obs["vector"])
        return self.fusion(torch.cat([vis, vec], dim=1))


class SmallDictExtractor(_DictEncoder):
    """Default encoder for PPO and A2C."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim, channels=(32, 64))


class SmallDictExtractor64(_DictEncoder):
    """Compact encoder for the small-network experiment."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 64):
        super().__init__(observation_space, features_dim, channels=(24, 48))
