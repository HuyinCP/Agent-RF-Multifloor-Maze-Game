"""Adaptive curriculum training (ALP-GMM and Mixed Uniform) over stored datasets.

Portelas et al. (2019), "Teacher algorithms for curriculum learning of Deep RL
in continuously parameterized environments", adapted to the continuous difficulty
descriptor space of stored scenarios so it can be compared directly against the
fixed sequential curriculum on the exact same train/validation/test splits.

Usage:
  python -m mfm.training.alp_gmm --mode alp_gmm --dataset maze_v1 --algo ppo --seed 0 --device cuda
  python -m mfm.training.alp_gmm --mode mixed   --dataset maze_v1 --algo ppo --seed 0 --device cuda
"""

import argparse
import json
import math
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mfm.config.curriculum import CURRICULUM
from mfm.config.training import (
    A2C_ROLLOUT_STEPS,
    CURRICULUM_PLAN,
    N_ENVS,
    PPO_ROLLOUT_STEPS,
    TrainingRun,
)
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.models.builders import build_model
from mfm.paths import OUTPUTS
from mfm.training.callbacks import LogCallback
from mfm.training.trainer import publish_checkpoint, publish_file, validate_policy, write_report

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

try:
    from sklearn.mixture import GaussianMixture
except ImportError:
    GaussianMixture = None


FEATURE_KEYS = (
    "shortest_path_length",
    "solution_length",
    "required_doors",
    "floor_transitions",
    "trap_density",
)


class ALPGMM:
    """Absolute Learning Progress — Gaussian Mixture Model teacher."""

    def __init__(
        self,
        param_bounds,
        *,
        n_components=5,
        random_ratio=0.2,
        fit_rate=40,
        min_samples=60,
        window_size=400,
        seed=0,
    ):
        self.bounds = np.asarray(param_bounds, dtype=np.float64)
        self.n_dims = len(self.bounds)
        self.n_components = n_components
        self.random_ratio = random_ratio
        self.fit_rate = fit_rate
        self.min_samples = min_samples
        self.window_size = window_size
        self.rng = np.random.RandomState(seed)

        self.all_params = []
        self.all_rewards = []
        self.all_alp = []
        self.gmm = None
        self._fallback_pool = None
        self._fallback_weights = None
        self._norm_hist = None
        self._kdtree = None

    def _normalize(self, params):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        span = np.where(hi > lo, hi - lo, 1.0)
        return (np.asarray(params, dtype=np.float64) - lo) / span

    def _denormalize(self, normed):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return np.asarray(normed, dtype=np.float64) * (hi - lo) + lo

    def _compute_alp(self, params, reward):
        if len(self.all_params) < 2:
            return abs(float(reward))
        norm_p = self._normalize(params)
        if self._kdtree is not None:
            _, idx = self._kdtree.query(norm_p.reshape(1, -1), k=1)
            nearest = int(idx[0])
        else:
            dists = np.linalg.norm(self._norm_hist - norm_p, axis=1)
            nearest = int(np.argmin(dists))
        return abs(float(reward) - self.all_rewards[nearest])

    def update(self, params, reward):
        alp = self._compute_alp(params, reward)
        arr = np.asarray(params, dtype=np.float64)
        self.all_params.append(arr)
        self.all_rewards.append(float(reward))
        self.all_alp.append(float(alp))

        norm_row = self._normalize(arr).reshape(1, -1)
        if self._norm_hist is None:
            self._norm_hist = norm_row
        else:
            self._norm_hist = np.vstack((self._norm_hist, norm_row))
        if cKDTree is not None:
            self._kdtree = cKDTree(self._norm_hist)

        n = len(self.all_params)
        if n >= self.min_samples and n % self.fit_rate == 0:
            self._fit()
        return alp

    def _fit(self):
        w = self.window_size
        norm_params = self._norm_hist[-w:]
        alp_arr = np.asarray(self.all_alp[-w:], dtype=np.float64)
        weights = alp_arr + 1e-6
        weights /= weights.sum()

        if GaussianMixture is not None:
            n_comp = min(self.n_components, max(2, len(norm_params) // 10))
            n_draw = max(200, len(norm_params))
            indices = self.rng.choice(len(norm_params), size=n_draw, p=weights, replace=True)
            weighted = norm_params[indices]
            try:
                gmm = GaussianMixture(
                    n_components=n_comp,
                    covariance_type="full",
                    reg_covar=1e-3,
                    max_iter=150,
                    random_state=int(self.rng.randint(100_000)),
                )
                gmm.fit(weighted)
                self.gmm = gmm
                return
            except Exception:
                pass
        # Lightweight kernel-density fallback when scikit-learn is unavailable.
        self._fallback_pool = norm_params.copy()
        self._fallback_weights = weights.copy()

    def sample(self):
        ready = self.gmm is not None or self._fallback_pool is not None
        if not ready or self.rng.random() < self.random_ratio:
            return np.array([self.rng.uniform(lo, hi) for lo, hi in self.bounds], dtype=np.float64)
        if self.gmm is not None:
            raw, _ = self.gmm.sample(1)
            normed = np.clip(raw[0], 0.0, 1.0)
        else:
            idx = int(self.rng.choice(len(self._fallback_pool), p=self._fallback_weights))
            noise = self.rng.normal(0.0, 0.08, size=self.n_dims)
            normed = np.clip(self._fallback_pool[idx] + noise, 0.0, 1.0)
        return np.clip(self._denormalize(normed), self.bounds[:, 0], self.bounds[:, 1])

    def stats(self):
        if not self.all_alp:
            return {"total_updates": 0, "gmm_fitted": False}
        recent = self.all_alp[-50:]
        return {
            "total_updates": len(self.all_alp),
            "mean_alp_recent": float(np.mean(recent)),
            "max_alp_recent": float(np.max(recent)),
            "gmm_fitted": self.gmm is not None or self._fallback_pool is not None,
        }


def scenario_feature_vector(scenario):
    """Map one Scenario to a continuous difficulty feature vector."""
    m = scenario.metrics
    return np.array(
        [float(scenario.level)] + [float(m.get(key, 0.0)) for key in FEATURE_KEYS],
        dtype=np.float64,
    )


class DatasetCurriculumSampler:
    """Sample training scenarios from a stored dataset via ALP-GMM or uniform mixing."""

    def __init__(self, dataset, *, mode="alp_gmm", seed=0, max_per_level=None, **alp_kwargs):
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.mode = mode
        self.rng = np.random.RandomState(seed)

        ids = self.dataset.ids(split="train")
        if max_per_level is not None:
            by_lvl = {}
            for sid in ids:
                by_lvl.setdefault(sid.split("_", 1)[0], []).append(sid)
            ids = [sid for lvl in sorted(by_lvl) for sid in by_lvl[lvl][:max_per_level]]
        self.scenario_ids = ids
        self.features = np.vstack(
            [scenario_feature_vector(self.dataset.load(sid)) for sid in self.scenario_ids]
        )
        self.levels = [int(sid.split("_")[0][1:]) for sid in self.scenario_ids]
        lo = self.features.min(axis=0)
        hi = self.features.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        self._norm_features = (self.features - lo) / span
        self._lo = lo
        self._span = span
        self.bounds = list(zip(lo.tolist(), hi.tolist(), strict=True))
        self.teacher = ALPGMM(self.bounds, seed=seed, **alp_kwargs) if mode == "alp_gmm" else None
        self.sampled_levels = Counter()
        self.episodes_recorded = 0

    def sample(self):
        if self.mode == "mixed":
            idx = int(self.rng.randint(len(self.scenario_ids)))
        elif self.mode == "alp_gmm":
            target = self.teacher.sample()
            norm_target = (target - self._lo) / self._span
            dists = np.linalg.norm(self._norm_features - norm_target, axis=1)
            # Sample among top-k closest scenarios so one point does not collapse to a single map.
            k = min(8, len(self.scenario_ids))
            top_k = np.argpartition(dists, k - 1)[:k]
            idx = int(self.rng.choice(top_k))
        else:
            raise ValueError(f"Unknown curriculum mode: {self.mode}")
        self.sampled_levels[self.levels[idx]] += 1
        return self.scenario_ids[idx], self.features[idx]

    def update(self, features, raw_return):
        self.episodes_recorded += 1
        if self.teacher is not None:
            return self.teacher.update(features, raw_return)
        return 0.0


class CurriculumSamplingEnv(gym.Env):
    """Wrap MazeEnv so every reset draws its scenario from a shared curriculum sampler."""

    def __init__(self, dataset, sampler: DatasetCurriculumSampler):
        super().__init__()
        self.env = MazeEnv(dataset=dataset, split="train", level=None)
        self.sampler = sampler
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._active_features = None
        self._ep_return = 0.0

    def reset(self, *, seed=None, options=None):
        sid, feat = self.sampler.sample()
        self._active_features = feat
        self._ep_return = 0.0
        return self.env.reset(seed=seed, options={"scenario_id": sid})

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self._ep_return += float(reward)
        if (term or trunc) and self._active_features is not None:
            self.sampler.update(self._active_features, self._ep_return)
            self._active_features = None
        return obs, reward, term, trunc, info

    def close(self):
        self.env.close()


def validate_all_levels(model, run):
    """Evaluate policy on all 9 validation levels and return macro averages + per-level details."""
    per_level = {}
    win_rates = []
    returns = []
    for lvl in sorted(CURRICULUM.keys()):
        metrics = validate_policy(model, run, lvl)
        per_level[str(lvl)] = metrics
        win_rates.append(metrics["win_rate"])
        returns.append(metrics["mean_return_raw"])
    return {
        "mean_win_rate": float(np.mean(win_rates)),
        "mean_return_raw": float(np.mean(returns)),
        "per_level": per_level,
    }


def train_adaptive(
    prefix: str,
    run: TrainingRun,
    *,
    mode: str = "alp_gmm",
    total_timesteps: int | None = None,
    eval_every: int = 335_000,
):
    """Train one policy with ALP-GMM or mixed-uniform curriculum on a stored dataset."""
    if not run.dataset:
        raise ValueError("train_adaptive requires run.dataset (e.g., 'maze_v1')")
    if total_timesteps is None:
        total_timesteps = sum(stage["timesteps"] for stage in CURRICULUM_PLAN)
    block = N_ENVS * math.lcm(PPO_ROLLOUT_STEPS, A2C_ROLLOUT_STEPS)
    aligned_eval = max(block, math.ceil(eval_every / block) * block)
    aligned_total = max(block, math.ceil(total_timesteps / block) * block)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=OUTPUTS, prefix=f"{prefix}_run_"))
    print(f"Training {prefix} ({mode}) on {run.device} for {aligned_total:,} steps. Artifacts: {directory}")

    dataset = Dataset(run.dataset)
    sampler = DatasetCurriculumSampler(
        dataset,
        mode=mode,
        seed=run.seed or 0,
        max_per_level=run.max_train_per_level,
    )

    def make_sub(idx):
        def _init():
            env = CurriculumSamplingEnv(dataset, sampler)
            env.reset(seed=(run.seed or 0) + idx * 1000)
            return env
        return _init

    base = DummyVecEnv([make_sub(i) for i in range(N_ENVS)])
    vec = VecNormalize(base, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=run.gamma)
    model = build_model(vec, run)

    report = {
        "config": asdict(run),
        "mode": mode,
        "total_timesteps": aligned_total,
        "status": "running",
        "evaluations": [],
    }
    report["config"]["dataset"] = str(run.dataset)
    write_report(directory, report)

    best_score = None
    best_ckpt = None
    remaining = aligned_total
    eval_idx = 0
    try:
        with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            callback = LogCallback(stream=stream, level=0)
            while remaining > 0:
                chunk = min(aligned_eval, remaining)
                model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
                remaining -= chunk
                eval_idx += 1
                val = validate_all_levels(model, run)
                score = (val["mean_win_rate"], val["mean_return_raw"])
                ckpt = directory / f"eval_{eval_idx}"
                ckpt.mkdir()
                model.save(ckpt / "model.zip")
                vec.save(ckpt / "vecnormalize.pkl")
                if best_score is None or score >= best_score:
                    best_score = score
                    best_ckpt = ckpt
                snap = {
                    "checkpoint": ckpt.name,
                    "timesteps": int(model.num_timesteps),
                    "mean_win_rate": val["mean_win_rate"],
                    "mean_return_raw": val["mean_return_raw"],
                    "level_win_rates": {k: v["win_rate"] for k, v in val["per_level"].items()},
                    "sampled_levels": dict(sorted(sampler.sampled_levels.items())),
                    "teacher_stats": sampler.teacher.stats() if sampler.teacher else None,
                }
                report["evaluations"].append(snap)
                write_report(directory, report)
                lvl_str = " ".join(
                    f"L{k}:{v['win_rate']:.0%}" for k, v in val["per_level"].items()
                )
                print(
                    f"  step={model.num_timesteps:>8,d} | mean_val_win={val['mean_win_rate']:.1%} "
                    f"return={val['mean_return_raw']:+.2f} | {lvl_str}"
                )
    finally:
        vec.close()

    publish_checkpoint(best_ckpt, directory / "best.zip")
    publish_checkpoint(ckpt, directory / "last.zip")
    publish_checkpoint(best_ckpt, directory / "final.zip")
    publish_file(directory / "final.zip", OUTPUTS / f"{prefix}_final.zip")

    best_model = type(model).load(best_ckpt / "model.zip", device=run.device)
    report["final_validation"] = validate_all_levels(best_model, run)["per_level"]
    report["best"] = best_ckpt.name
    report["last"] = ckpt.name
    report["status"] = "completed"
    write_report(directory, report)
    print(f"Completed {prefix} ({mode}). Best checkpoint: {best_ckpt.name} (mean_val_win={best_score[0]:.1%})")
    return directory / "final.zip"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train with ALP-GMM or Mixed Uniform curriculum")
    ap.add_argument("--mode", choices=("alp_gmm", "mixed"), default="alp_gmm")
    ap.add_argument("--algo", choices=("ppo", "a2c"), default="ppo")
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=335_000)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--max-train-per-level", type=int, default=None)
    args = ap.parse_args(argv)

    for seed in args.seed:
        run = TrainingRun(
            args.algo,
            device=args.device,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            dataset=args.dataset,
            seed=seed,
            max_train_per_level=args.max_train_per_level,
        )
        prefix = f"{args.mode}_{args.algo}_{Path(args.dataset).name}"
        if args.max_train_per_level is not None:
            prefix += f"_n{args.max_train_per_level}"
        prefix += f"_s{seed}"
        train_adaptive(
            prefix,
            run,
            mode=args.mode,
            total_timesteps=args.total_timesteps,
            eval_every=args.eval_every,
        )


if __name__ == "__main__":
    main()
