"""Episode collection and aggregate policy metrics."""

import copy

import numpy as np

from mfm.config.curriculum import CURRICULUM
from mfm.env import MazeEnv


def evaluate(
    model,
    level_config,
    n_episodes=30,
    seeds=None,
    dataset=None,
    level=None,
    split="validation",
):
    """Use the training seed range, or a stored split when a dataset is given."""
    if dataset is not None:
        return evaluate_scenarios(model, dataset, split, level, n_episodes)
    if seeds is None:
        seeds = range(9000, 9000 + n_episodes)
    results = [
        play_episode(model, copy.deepcopy(level_config), seed)
        for seed in seeds[:n_episodes]
    ]
    return float(np.mean([r for r, _ in results])), float(
        np.mean([info["win"] for _, info in results])
    )


def evaluate_scenarios(model, dataset, split="test", level=None, limit=None):
    """Play every stored scenario of a split once, in ID order."""
    env = MazeEnv(dataset=dataset, split=split, level=level)
    ids = env.source.pool[:limit]
    results = [_rollout(model, env, {"scenario_id": sid}) for sid in ids]
    return float(np.mean([r for r, _ in results])), float(
        np.mean([info["win"] for _, info in results])
    )


def play_episode(model, cfg, seed):
    return _rollout(model, MazeEnv(config=cfg), None, seed)


def _rollout(model, env, options=None, seed=None):
    obs, _ = env.reset(seed=seed, options=options)
    total = 0.0
    while True:
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(int(action))
        total += reward
        if term or trunc:
            return total, dict(info, truncated=trunc)


def evaluate_one_level(model_or_none, level, n_maps, seed_base, label="model"):
    cfg = copy.deepcopy(CURRICULUM[level])
    seeds = [seed_base + i for i in range(n_maps)]
    returns_list = []
    terminations = {"win": 0, "timeout": 0, "death": 0}
    steps_list = []
    max_theoretical_list = []

    for seed in seeds:
        total_r, info = play_episode(model_or_none, cfg, seed)
        steps = info["steps"]
        trunc = info["truncated"]
        returns_list.append(total_r)
        steps_list.append(steps)
        if info.get("win", False):
            terminations["win"] += 1
        elif trunc:
            terminations["timeout"] += 1
        else:
            terminations["death"] += 1
        mt = info.get("max_theoretical_reward")
        if mt is not None:
            max_theoretical_list.append(mt)

    mean_reward = float(np.mean(returns_list))
    std_reward = float(np.std(returns_list))
    success_rate = terminations["win"] / n_maps
    mean_steps = float(np.mean(steps_list))
    # Regret: nếu có max_theoretical thì regret = mean(max_theoretical - return), không thì dùng 1 - success_rate
    if max_theoretical_list:
        mean_max = float(np.mean(max_theoretical_list))
        regret = mean_max - mean_reward
    else:
        regret = 1.0 - success_rate  # proxy

    return {
        "level": level,
        "name": cfg.get("name", f"L{level}"),
        "n_maps": n_maps,
        "seed_base": seed_base,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "success_rate": success_rate,
        "mean_steps": mean_steps,
        "returns": returns_list,
        "terminations": terminations,
        "steps": steps_list,
        "regret": regret,
        "mean_max_theoretical": float(np.mean(max_theoretical_list))
        if max_theoretical_list
        else None,
    }
