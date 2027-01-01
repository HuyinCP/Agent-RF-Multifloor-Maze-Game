"""Sanity check: can the policy learn one fixed, verified map?

    python -m mfm.training.single_map --scenario L01_S0000 L05_S0000 --algo ppo

Compare encoders on the same scenario and budget with ``--full-budget``.
Results go to ``outputs/single_map/`` together with the model.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mfm.config.training import TrainingRun
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.models.builders import build_model
from mfm.paths import OUTPUTS

RESULTS_DIR = OUTPUTS / "single_map"
PROGRESS = ("visited_tiles", "keys_collected", "doors_opened", "floor_changes", "stationary_ratio")


def rollout(env, policy=None, rng=None):
    """Play one episode. ``policy`` maps obs to an action; None means uniform random."""
    obs, _ = env.reset()
    total = 0.0
    stationary = 0
    while True:
        before = (env.agent.x, env.agent.y, env.agent.floor)
        action = policy(obs) if policy else int(rng.integers(env.action_space.n))
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        after = (env.agent.x, env.agent.y, env.agent.floor)
        stationary += before == after
        if term or trunc:
            return {
                "return": total,
                "win": bool(info["win"]),
                "steps": info["steps"],
                "outcome": info["outcome"],
                "visited_tiles": len(env.agent.visited),
                "keys_collected": info["keys_collected"],
                "doors_opened": info["doors_opened"],
                "floor_changes": info["floor_changes"],
                "stationary_ratio": stationary / info["steps"],
            }


def summarize(episodes):
    return {
        "win_rate": float(np.mean([e["win"] for e in episodes])),
        "mean_return": float(np.mean([e["return"] for e in episodes])),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "outcomes": {k: sum(e["outcome"] == k for e in episodes)
                     for k in ("win", "death", "timeout")},
        **{f"mean_{key}": float(np.mean([e[key] for e in episodes])) for key in PROGRESS},
    }


class FixedMapEval(BaseCallback):
    """Evaluate the deterministic policy periodically and stop once it is mastered."""

    def __init__(self, make_env, every, episodes, target, patience, stop_when_solved):
        super().__init__()
        self.env = make_env()
        self.every, self.episodes = every, episodes
        self.target, self.patience = target, patience
        self.curve, self.streak, self.train_wins = [], 0, []
        self.solved_at = None
        self.stop_when_solved = stop_when_solved

    def _policy(self, obs):
        return int(self.model.predict(obs, deterministic=True)[0])

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if done:
                self.train_wins.append(float(info["win"]))
        if self.n_calls % max(1, self.every // self.training_env.num_envs):
            return True
        stats = summarize([rollout(self.env, self._policy) for _ in range(self.episodes)])
        stats["timesteps"] = self.num_timesteps
        stats["train_win_rate"] = float(np.mean(self.train_wins[-100:] or [0.0]))
        self.curve.append(stats)
        print(
            f"    {self.num_timesteps:>8d} | eval win {stats['win_rate']:.0%} "
            f"steps {stats['mean_steps']:.0f} | train win {stats['train_win_rate']:.0%} "
            f"| visited {stats['mean_visited_tiles']:.0f} doors {stats['mean_doors_opened']:.0f} "
            f"floor changes {stats['mean_floor_changes']:.0f}"
        )
        self.streak = self.streak + 1 if stats["win_rate"] >= self.target else 0
        if self.solved_at is None and self.streak >= self.patience:
            self.solved_at = self.num_timesteps
            return not self.stop_when_solved
        return True


def run_one(dataset, scenario_id, args):
    scenario = Dataset(dataset).load(scenario_id)

    def make_env():
        return MazeEnv(dataset=dataset, scenario_id=scenario_id)

    rng = np.random.default_rng(args.seed)
    random_stats = summarize([rollout(make_env(), rng=rng) for _ in range(50)])
    print(
        f"\n== {scenario_id} | level {scenario.level} | solution {len(scenario.solution)} "
        f"steps | budget {scenario.config['max_steps']} | random win "
        f"{random_stats['win_rate']:.0%}"
    )
    vec = DummyVecEnv([make_env] * args.n_envs)
    vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    run = TrainingRun(args.algo, args.device, extractor=args.extractor, seed=args.seed)
    model = build_model(vec, run)
    callback = FixedMapEval(
        make_env, args.eval_every, args.eval_episodes, args.target, args.patience,
        stop_when_solved=not args.full_budget,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callback)
    elapsed = time.time() - t0
    final = summarize([rollout(make_env(), callback._policy) for _ in range(args.eval_episodes)])
    result = {
        "scenario_id": scenario_id,
        "level": scenario.level,
        "algorithm": args.algo,
        "dataset": str(dataset),
        "extractor": args.extractor,
        "parameters": sum(parameter.numel() for parameter in model.policy.parameters()),
        "seed": args.seed,
        "solution_length": len(scenario.solution),
        "step_budget": scenario.config["max_steps"],
        "random_policy": random_stats,
        "final": final,
        "solved": callback.solved_at is not None,
        "solved_at": callback.solved_at,
        "timesteps": model.num_timesteps,
        "seconds": round(elapsed, 1),
        "curve": callback.curve,
        "settings": {
            "device": args.device,
            "n_envs": args.n_envs,
            "requested_timesteps": args.timesteps,
            "eval_every": args.eval_every,
            "eval_episodes": args.eval_episodes,
            "target": args.target,
            "patience": args.patience,
            "full_budget": args.full_budget,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_spatial" if args.extractor == "spatial" else ""
    stem = args.output_dir / f"{args.algo}_{scenario_id}_s{args.seed}{suffix}"
    model.save(stem.with_suffix(".zip"))
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    status = f"SOLVED at {callback.solved_at:,}" if result["solved"] else "NOT SOLVED"
    print(
        f"  {status} | final win {final['win_rate']:.0%}, steps {final['mean_steps']:.0f} "
        f"(solution {len(scenario.solution)}) | {elapsed:.0f}s"
    )
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Overfit one fixed map as a sanity check")
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--scenario", nargs="+", default=["L01_S0000"])
    ap.add_argument("--algo", choices=("ppo", "a2c"), default="ppo")
    ap.add_argument("--extractor", choices=("global", "spatial"), default="global")
    ap.add_argument("--full-budget", action="store_true", help="Keep training after mastery.")
    ap.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--target", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    results = [run_one(args.dataset, sid, args) for sid in args.scenario]
    print("\nscenario      level  solved_at  final_win  steps/solution")
    for r in results:
        print(
            f"{r['scenario_id']:<13} {r['level']:>5}  {str(r['solved_at']):>9}  "
            f"{r['final']['win_rate']:>8.0%}  {r['final']['mean_steps']:.0f}/{r['solution_length']}"
        )


if __name__ == "__main__":
    main()
