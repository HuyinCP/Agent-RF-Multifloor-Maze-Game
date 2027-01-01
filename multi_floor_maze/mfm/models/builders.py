"""Construct a Stable-Baselines3 policy for one training run."""

from stable_baselines3 import A2C, PPO
from torch import nn

from mfm.config.training import TrainingRun
from mfm.models.extractors import SmallDictExtractor, SmallDictExtractor64


def build_model(env, run: TrainingRun):
    small = run.features_dim == 64
    layers = [64, 32] if small else [128, 64]
    policy_kwargs = {
        "features_extractor_class": SmallDictExtractor64
        if small
        else SmallDictExtractor,
        "features_extractor_kwargs": {"features_dim": run.features_dim},
        "net_arch": {"pi": layers, "vf": layers.copy()},
        "activation_fn": nn.ReLU,
    }
    common = {
        "gamma": run.gamma,
        "gae_lambda": 0.95,
        "ent_coef": run.ent_coef,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": policy_kwargs,
        "device": run.device,
        "verbose": 0,
    }
    if run.algorithm == "a2c":
        return A2C("MultiInputPolicy", env, learning_rate=7e-4, n_steps=16, **common)
    if run.algorithm == "ppo":
        return PPO(
            "MultiInputPolicy",
            env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=128,
            n_epochs=4,
            clip_range=0.2,
            **common,
        )
    raise ValueError(f"Unknown algorithm: {run.algorithm}")
