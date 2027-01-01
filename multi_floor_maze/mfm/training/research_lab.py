"""Iterative RL research lab: MaskablePPO, RecurrentPPO, CoordSpatial, FrameStack, Rehearsal & PLR.

Supports clean, reproducible ablations on stored datasets (e.g. maze_v1) with
full benchmark.py compatibility:
- Algorithms: ppo, maskable_ppo (Huang & Ontanon 2022), recurrent_ppo (LSTM)
- Extractors: global (SmallDictExtractor), spatial (SpatialDictExtractor),
  coord_spatial (IMPALA-ResNet + CoordConv + compact 3x3 + center + max pool)
- Curricula:
  * rehearsal: Error-Prioritized Progressive Frontier Rehearsal (anti-forgetting)
  * plr: Prioritized Level Replay (Jiang et al., ICML 2021) using exact L1 value error + staleness
  * alp_gmm / mixed: reuse DatasetCurriculumSampler
- Training enhancements: frame_stack, lr_decay (linear), ent_coef, n_envs, inv_explore
"""

import argparse
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

from mfm.config.curriculum import CURRICULUM
from mfm.config.training import CURRICULUM_PLAN, LOG_INTERVAL, PPO_ROLLOUT_STEPS
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.wrappers import (
    ActionMaskWrapper,
    BeBoldExplorationWrapper,
    D4SymmetryWrapper,
    FrameStackDictWrapper,
    InventoryExplorationWrapper,
    compute_action_mask,
)
from mfm.evaluation.benchmark import benchmark_dataset
from mfm.models.advanced_extractors import (
    CoordSpatialExtractor,
    DeepPlanningConvExtractor,
    RelationalSpatialExtractor,
    SimBaCoordExtractor,
)
from mfm.models.extractors import (
    SmallDictExtractor,
    SmallDictExtractor64,
    SpatialDictExtractor,
)
from mfm.paths import OUTPUTS
from mfm.training.alp_gmm import DatasetCurriculumSampler
from mfm.training.callbacks import episode_metrics
from mfm.training.trainer import publish_checkpoint, publish_file, write_report


def linear_schedule(initial_lr: float, min_ratio: float = 0.1):
    """Decay learning rate linearly from initial_lr down to initial_lr * min_ratio."""
    def _schedule(progress_remaining: float) -> float:
        return initial_lr * (min_ratio + (1.0 - min_ratio) * progress_remaining)
    return _schedule


def cosine_schedule(initial_lr: float, min_ratio: float = 0.1):
    """Smooth cosine decay from initial_lr down to initial_lr * min_ratio across the full run."""
    def _schedule(progress_remaining: float) -> float:
        progress = 1.0 - float(progress_remaining)
        cos_part = 0.5 * (1.0 + math.cos(math.pi * progress))
        return initial_lr * (min_ratio + (1.0 - min_ratio) * cos_part)
    return _schedule


class RehearsalFrontierSampler:
    """Progressive frontier curriculum with error-prioritized anti-forgetting rehearsal.

    Maintains an active frontier level F in [1..9]:
    - With prob (1 - replay_prob), samples a train scenario from frontier F.
    - With prob replay_prob, samples from earlier levels 1..F-1 weighted inversely
      by their latest validation win rate: w_l = (1.05 - win_rate[l])^2, giving
      extra rehearsal to any level exhibiting catastrophic forgetting.
    - Advances F early if validation win rate on F reaches mastery, or smoothly
      along scheduled milestones so training never hard-stops on one level.
    """

    def __init__(self, dataset, *, seed=0, replay_prob=0.35, max_per_level=None):
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.rng = np.random.RandomState(seed)
        self.replay_prob = float(replay_prob)
        self.levels = sorted(CURRICULUM.keys())
        self.by_level = {}
        for lvl in self.levels:
            ids = self.dataset.ids(split="train", level=lvl)
            if max_per_level is not None:
                ids = ids[:max_per_level]
            self.by_level[lvl] = ids
        self.frontier = self.levels[0]
        self.val_win_rates = {lvl: 0.0 for lvl in self.levels}
        self.mastery_targets = {s["level"]: s["mastery"] for s in CURRICULUM_PLAN}
        self.sampled_levels = Counter()

    def update_validation(self, per_level_win_rates: dict[int, float], progress_fraction: float):
        for lvl, wr in per_level_win_rates.items():
            self.val_win_rates[int(lvl)] = float(wr)
        # Scheduled frontier ensures full 1..9 exposure by ~70% of total budget.
        scheduled = min(self.levels[-1], 1 + int(progress_fraction / 0.70 * (len(self.levels) - 1)))
        while (
            self.frontier < self.levels[-1]
            and self.val_win_rates.get(self.frontier, 0.0)
            >= self.mastery_targets.get(self.frontier, 0.5)
        ):
            self.frontier += 1
        if scheduled > self.frontier:
            self.frontier = scheduled

    def sample(self):
        if self.frontier == self.levels[0] or self.rng.random() >= self.replay_prob:
            lvl = self.frontier
        else:
            earlier = [l for l in self.levels if l < self.frontier]
            weights = np.array(
                [(1.05 - self.val_win_rates.get(l, 0.0)) ** 2 for l in earlier],
                dtype=np.float64,
            )
            weights /= weights.sum()
            lvl = int(self.rng.choice(earlier, p=weights))
        pool = self.by_level[lvl]
        sid = pool[int(self.rng.randint(len(pool)))]
        self.sampled_levels[lvl] += 1
        return sid, np.array([float(lvl)], dtype=np.float64)

    def update(self, scenario_id, score):
        return 0.0


class ZPDFrontierSampler:
    """Zone-of-Proximal-Development (ProCuRL-Target / Rehearsal) smooth frontier sampler.

    Avoids sudden distribution shock onto unsolvable L9 maps:
    - Active frontier F is the lowest level whose latest validation win rate < zpd_target.
    - Allocates ~45% to frontier F, ~15% scouting F+1 (if F < 9), and ~40% error-weighted
      rehearsal across earlier levels 1..F-1 so earlier mastery never collapses.
    """

    def __init__(self, dataset, *, seed=0, zpd_target=0.70, fullreach=False, max_per_level=None):
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.rng = np.random.RandomState(seed)
        self.zpd_target = float(zpd_target)
        self.fullreach = bool(fullreach)
        self.levels = sorted(CURRICULUM.keys())
        self.by_level = {}
        for lvl in self.levels:
            ids = self.dataset.ids(split="train", level=lvl)
            if max_per_level is not None:
                ids = ids[:max_per_level]
            self.by_level[lvl] = ids
        self.frontier = self.levels[0]
        self.val_win_rates = {lvl: 0.0 for lvl in self.levels}
        self.sampled_levels = Counter()

    def update_validation(self, per_level_win_rates: dict[int, float], progress_fraction: float = 0.0):
        for lvl, wr in per_level_win_rates.items():
            self.val_win_rates[int(lvl)] = float(wr)
        f = self.levels[-1]
        for lvl in self.levels:
            if self.fullreach:
                target = 0.70 if lvl <= 6 else (0.45 if lvl == 7 else 0.35)
            else:
                target = self.zpd_target if lvl <= 6 else min(self.zpd_target, 0.55)
            if self.val_win_rates.get(lvl, 0.0) < target:
                f = lvl
                break
        self.frontier = f

    def sample(self):
        f = self.frontier
        earlier = [l for l in self.levels if l < f]
        above = [l for l in self.levels if l > f]
        scout = f + 1 if f < self.levels[-1] else None
        r = self.rng.random()
        if not earlier:
            lvl = scout if (scout is not None and r < 0.20) else f
        else:
            if self.fullreach and above and f >= 6 and r < 0.20:
                # Once L1..L5 are mastered, scout ALL remaining harder levels (L7..L9) smoothly!
                lvl = int(self.rng.choice(above))
            elif scout is not None and r < 0.15:
                lvl = scout
            elif r < (0.60 if scout is not None else 0.55):
                lvl = f
            else:
                weights = np.array(
                    [(1.05 - self.val_win_rates.get(l, 0.0)) ** 2 for l in earlier],
                    dtype=np.float64,
                )
                weights /= weights.sum()
                lvl = int(self.rng.choice(earlier, p=weights))
        pool = self.by_level[lvl]
        sid = pool[int(self.rng.randint(len(pool)))]
        self.sampled_levels[lvl] += 1
        return sid, np.array([float(lvl)], dtype=np.float64)

    def update(self, scenario_id, score):
        return 0.0


class PLRSampler:
    """Prioritized Level Replay (Jiang et al., ICML 2021) over stored training scenarios.

    Combines rank-based L1 value-error prioritization P_S(i) with staleness P_C(i):
      P_replay(i) = (1 - rho) * P_S(i) + rho * P_C(i)
    Starts by introducing unseen scenarios in difficulty order (level 1 -> 9) so early
    rollouts build foundational skills before replaying high-value-error frontiers.
    """

    def __init__(
        self,
        dataset,
        *,
        seed=0,
        beta=0.3,
        rho=0.3,
        ema_alpha=0.3,
        max_per_level=None,
    ):
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.rng = np.random.RandomState(seed)
        self.beta = float(beta)
        self.rho = float(rho)
        self.ema_alpha = float(ema_alpha)

        ids = []
        for lvl in sorted(CURRICULUM.keys()):
            lvl_ids = self.dataset.ids(split="train", level=lvl)
            if max_per_level is not None:
                lvl_ids = lvl_ids[:max_per_level]
            ids.extend(lvl_ids)
        self.scenario_ids = ids
        self.id_to_idx = {sid: idx for idx, sid in enumerate(self.scenario_ids)}
        self.levels = [int(sid.split("_")[0][1:]) for sid in self.scenario_ids]
        self.n = len(self.scenario_ids)
        self.scores = np.zeros(self.n, dtype=np.float64)
        self.seen = np.zeros(self.n, dtype=bool)
        self.last_seen = np.zeros(self.n, dtype=np.int64)
        self.unseen_queue = list(range(self.n))
        self.counter = 0
        self.sampled_levels = Counter()

    def sample(self):
        self.counter += 1
        seen_indices = np.flatnonzero(self.seen)
        # Introduce unseen scenarios smoothly (ordered L1 -> L9) while replaying seen frontier.
        unseen_ratio = len(self.unseen_queue) / self.n
        draw_new = len(seen_indices) < 20 or (
            len(self.unseen_queue) > 0 and self.rng.random() < max(0.20, 0.5 * unseen_ratio)
        )
        if draw_new and self.unseen_queue:
            idx = self.unseen_queue.pop(0)
            self.seen[idx] = True
            self.last_seen[idx] = self.counter
            self.scores[idx] = 1.0
        else:
            seen_scores = self.scores[seen_indices]
            order = np.argsort(-seen_scores)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            p_s = ranks.astype(np.float64) ** (-1.0 / self.beta)
            p_s /= p_s.sum()

            staleness = np.maximum(1, self.counter - self.last_seen[seen_indices]).astype(np.float64)
            p_c = staleness / staleness.sum()

            probs = (1.0 - self.rho) * p_s + self.rho * p_c
            probs /= probs.sum()
            idx = int(self.rng.choice(seen_indices, p=probs))
            self.last_seen[idx] = self.counter

        self.sampled_levels[self.levels[idx]] += 1
        return self.scenario_ids[idx], np.array([float(self.levels[idx])], dtype=np.float64)

    def update(self, scenario_id, score):
        idx = self.id_to_idx.get(scenario_id)
        if idx is None:
            return 0.0
        val = float(max(0.0, score))
        if not self.seen[idx]:
            self.seen[idx] = True
            self.scores[idx] = val
        else:
            self.scores[idx] = (1.0 - self.ema_alpha) * self.scores[idx] + self.ema_alpha * val
        return self.scores[idx]


class LabSamplingEnv(gym.Env):
    """Wrap MazeEnv with dynamic curriculum sampling, optional exploration bonus, frame stack & masking."""

    def __init__(
        self,
        dataset,
        sampler,
        *,
        frame_stack: int = 1,
        action_mask: bool = False,
        enemy_aware_shoot: bool = False,
        inv_explore: bool = False,
        bebold: bool = False,
        d4_aug: bool = False,
        aug_seed: int = 0,
    ):
        super().__init__()
        env = MazeEnv(dataset=dataset, split="train", level=None)
        if bebold:
            env = BeBoldExplorationWrapper(env)
        elif inv_explore:
            env = InventoryExplorationWrapper(env)
        if d4_aug:
            env = D4SymmetryWrapper(env, seed=aug_seed, enemy_aware_shoot=enemy_aware_shoot)
        if frame_stack > 1:
            env = FrameStackDictWrapper(env, n_stack=frame_stack)
        if action_mask:
            env = ActionMaskWrapper(env, enemy_aware_shoot=enemy_aware_shoot)
        self.env = env
        self.sampler = sampler
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._active_sid = None
        self._active_feat = None
        self._enemy_aware_shoot = bool(enemy_aware_shoot)

    def action_masks(self) -> np.ndarray:
        if hasattr(self.env, "action_masks"):
            return self.env.action_masks()
        return compute_action_mask(self.env, enemy_aware_shoot=self._enemy_aware_shoot)

    def reset(self, *, seed=None, options=None):
        sid, feat = self.sampler.sample()
        self._active_sid = sid
        self._active_feat = feat
        return self.env.reset(seed=seed, options={"scenario_id": sid})

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if (term or trunc) and self._active_sid is not None:
            if isinstance(self.sampler, DatasetCurriculumSampler):
                self.sampler.update(self._active_feat, float(info["total_reward"]))
            self._active_sid = None
        return obs, reward, term, trunc, info

    def close(self):
        self.env.close()


class LabCallback(BaseCallback):
    """Track episodic metrics, feed L1 value-error scores to PLR, and run optional SIL / ExIt-SIL."""

    def __init__(
        self,
        *,
        sampler,
        gamma=0.99,
        stream=None,
        log_interval=LOG_INTERVAL,
        sil=False,
        exit_sil=False,
        action_mask=False,
        sil_capacity=12000,
        sil_updates_per_rollout=4,
        sil_batch_size=256,
        sil_coef=0.10,
        eval_hook=None,
        eval_every=None,
    ):
        super().__init__()
        self.sampler = sampler
        self.gamma = float(gamma)
        self.stream = stream
        self.log_interval = log_interval
        self.exit_sil = bool(exit_sil)
        self.sil = bool(sil or exit_sil)
        self.action_mask = bool(action_mask)
        self.sil_capacity = int(sil_capacity)
        self.sil_updates_per_rollout = 12 if self.exit_sil else int(sil_updates_per_rollout)
        self.sil_batch_size = int(sil_batch_size)
        self.sil_coef = 0.35 if self.exit_sil else float(sil_coef)
        self.eval_hook = eval_hook
        self.eval_every = int(eval_every) if eval_every is not None else None
        self.next_eval = self.eval_every
        self.next_log = None
        self.recent = []
        self._ep_rewards = None
        self._ep_values = None
        self._ep_traj = None
        # Stratified per-level SIL archive so rare L7-L9 wins are never evicted by L1-L5 wins!
        self._sil_by_level = {lvl: [] for lvl in range(1, 10)}
        self._sil_per_level_cap = max(1500, self.sil_capacity // 6)
        # Per-scenario best-win archive for ExIt-SIL (ReST / Expert Iteration, 100% Pure RL!)
        self._best_wins = {}  # sid -> (steps, neg_raw_return, lvl, list[transitions])
        self._best_wins_by_level = {lvl: [] for lvl in range(1, 10)}
        self._sil_rng = np.random.RandomState(0)
        self.sil_wins_stored = 0

    def _on_training_start(self):
        n = self.training_env.num_envs
        if self._ep_rewards is None:
            self._ep_rewards = [[] for _ in range(n)]
            self._ep_values = [[] for _ in range(n)]
            self._ep_traj = [[] for _ in range(n)]
            self.next_log = self.num_timesteps + self.log_interval

    def _on_step(self):
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]
        values = self.locals.get("values")
        vals_np = values.detach().cpu().numpy().reshape(-1) if values is not None else np.zeros(len(rewards))

        if self.sil:
            actions = self.locals.get("actions")
            # During callback._on_step(), model._last_obs and locals['action_masks'] hold exact pre-step state.
            last_obs = getattr(self.model, "_last_obs", None)
            masks_raw = self.locals.get("action_masks")
            masks_batch = np.asarray(masks_raw, dtype=bool) if masks_raw is not None else None

        for i in range(len(rewards)):
            self._ep_rewards[i].append(float(rewards[i]))
            self._ep_values[i].append(float(vals_np[i]))
            if self.sil and last_obs is not None and actions is not None:
                m_i = masks_batch[i] if masks_batch is not None else np.ones(10, dtype=bool)
                act_i = int(actions[i])
                m_i = m_i.copy()
                m_i[act_i] = True
                vis_dtype = np.float16 if self.exit_sil else np.float32
                self._ep_traj[i].append((
                    last_obs["visual"][i].astype(vis_dtype, copy=True),
                    last_obs["vector"][i].astype(np.float32, copy=True),
                    act_i,
                    m_i,
                    float(rewards[i]),
                ))

            if dones[i]:
                info = infos[i]
                record = episode_metrics(info)
                record.update(
                    timestep=int(self.num_timesteps),
                    episode_return_normalized=float(sum(self._ep_rewards[i])),
                )
                if isinstance(self.sampler, PLRSampler) and info.get("scenario_id"):
                    rew_seq = self._ep_rewards[i]
                    val_seq = self._ep_values[i]
                    g = 0.0
                    errs = []
                    for r_t, v_t in zip(reversed(rew_seq), reversed(val_seq), strict=True):
                        g = r_t + self.gamma * g
                        errs.append(abs(g - v_t))
                    l1_vloss = float(np.mean(errs)) if errs else 0.0
                    self.sampler.update(info["scenario_id"], l1_vloss)

                # Pure-RL Self-Imitation Learning (Oh et al. ICML 2018) / ExIt-SIL (ReST, 100% agent-discovered wins!)
                if self.sil and info.get("win") and self._ep_traj[i]:
                    sid = info.get("scenario_id") or "L01_S0000"
                    lvl = int(sid.split("_")[0][1:]) if sid.startswith("L") else 1
                    g = 0.0
                    ep_items = []
                    for vis, vec, act, m_i, r_t in reversed(self._ep_traj[i]):
                        g = r_t + self.gamma * g
                        ep_items.append((vis, vec, act, m_i, float(g), float(lvl)))
                    ep_items.reverse()
                    if self.exit_sil:
                        ep_steps = int(info.get("steps", len(ep_items)))
                        ep_raw = float(info.get("total_reward", 0.0))
                        rank = (ep_steps, -ep_raw)
                        prev = self._best_wins.get(sid)
                        if prev is None:
                            self._best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                            self._best_wins_by_level[lvl].append(sid)
                            self.sil_wins_stored += 1
                        elif rank <= (prev[0], prev[1]):
                            self._best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                            self.sil_wins_stored += 1
                    else:
                        bucket = self._sil_by_level.setdefault(lvl, [])
                        bucket.extend(ep_items)
                        self.sil_wins_stored += 1
                        if len(bucket) > self._sil_per_level_cap:
                            del bucket[: len(bucket) - self._sil_per_level_cap]

                self._ep_rewards[i].clear()
                self._ep_values[i].clear()
                self._ep_traj[i].clear()
                self.recent.append(record)
                if len(self.recent) > 100:
                    self.recent.pop(0)
                if self.stream is not None:
                    self.stream.write(json.dumps(record) + "\n")

        if self.num_timesteps >= self.next_log and self.recent:
            self.next_log = self.num_timesteps + self.log_interval
            outcomes = Counter(r["outcome"] for r in self.recent)
            raw = float(np.mean([r["episode_return_raw"] for r in self.recent]))
            if self.exit_sil:
                n_cov = len(self._best_wins)
                hi = " ".join(f"L{l}:{len(self._best_wins_by_level[l])}" for l in (7, 8, 9))
                sil_note = f" exit_archive={n_cov}({hi})"
            elif self.sil:
                sil_tot = sum(len(b) for b in self._sil_by_level.values())
                sil_hi = sum(len(self._sil_by_level[l]) for l in (7, 8, 9))
                sil_note = f" sil={sil_tot}(L7-9:{sil_hi})"
            else:
                sil_note = ""
            print(f"  step={self.num_timesteps:>8,d} raw={raw:+6.2f} outcomes={dict(outcomes)}{sil_note}")
        return True

    def _on_rollout_end(self):
        if self.stream is not None:
            self.stream.flush()
        if self.exit_sil:
            active_lvls = [l for l, sids in self._best_wins_by_level.items() if sids]
            total_items = sum(len(self._best_wins[s][3]) for l in active_lvls for s in self._best_wins_by_level[l])
            if total_items >= self.sil_batch_size:
                policy = self.model.policy
                device = self.model.device
                lvl_weights = np.array([float(l) ** 2.2 for l in active_lvls], dtype=np.float64)
                lvl_weights /= lvl_weights.sum()
                policy.set_training_mode(True)
                for _ in range(self.sil_updates_per_rollout):
                    chosen_lvls = self._sil_rng.choice(active_lvls, size=self.sil_batch_size, p=lvl_weights, replace=True)
                    batch = []
                    for lv in chosen_lvls:
                        sids = self._best_wins_by_level[int(lv)]
                        sid = sids[int(self._sil_rng.randint(len(sids)))]
                        traj = self._best_wins[sid][3]
                        batch.append(traj[int(self._sil_rng.randint(len(traj)))])
                    vis_t = torch.from_numpy(np.stack([x[0] for x in batch]).astype(np.float32)).to(device)
                    vec_t = torch.from_numpy(np.stack([x[1] for x in batch])).to(device)
                    act_t = torch.from_numpy(np.array([x[2] for x in batch], dtype=np.int64)).to(device)
                    ret_t = torch.from_numpy(np.array([x[4] for x in batch], dtype=np.float32)).to(device)
                    obs_t = {"visual": vis_t, "vector": vec_t}
                    if self.action_mask:
                        mask_t = torch.from_numpy(np.stack([x[3] for x in batch])).to(device)
                        values, log_prob, entropy = policy.evaluate_actions(obs_t, act_t, action_masks=mask_t)
                    else:
                        values, log_prob, entropy = policy.evaluate_actions(obs_t, act_t)
                    values = values.reshape(-1)
                    nll_loss = -log_prob.mean()
                    vf_loss = 0.10 * (torch.clamp(ret_t - values, min=0.0) ** 2).mean()
                    ent_bonus = -0.01 * entropy.mean()
                    loss = self.sil_coef * (nll_loss + vf_loss) + ent_bonus
                    policy.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    policy.optimizer.step()
                policy.set_training_mode(False)
        elif self.sil:
            active_lvls = [l for l, b in self._sil_by_level.items() if b]
            total_items = sum(len(self._sil_by_level[l]) for l in active_lvls)
            if total_items >= self.sil_batch_size:
                policy = self.model.policy
                device = self.model.device
                lvl_weights = np.array([float(l) ** 2.0 for l in active_lvls], dtype=np.float64)
                lvl_weights /= lvl_weights.sum()
                policy.set_training_mode(True)
                for _ in range(self.sil_updates_per_rollout):
                    chosen_lvls = self._sil_rng.choice(active_lvls, size=self.sil_batch_size, p=lvl_weights, replace=True)
                    batch = []
                    for lv in chosen_lvls:
                        b = self._sil_by_level[int(lv)]
                        batch.append(b[int(self._sil_rng.randint(len(b)))])
                    vis_t = torch.from_numpy(np.stack([x[0] for x in batch])).to(device)
                    vec_t = torch.from_numpy(np.stack([x[1] for x in batch])).to(device)
                    act_t = torch.from_numpy(np.array([x[2] for x in batch], dtype=np.int64)).to(device)
                    ret_t = torch.from_numpy(np.array([x[4] for x in batch], dtype=np.float32)).to(device)
                    obs_t = {"visual": vis_t, "vector": vec_t}
                    if self.action_mask:
                        mask_t = torch.from_numpy(np.stack([x[3] for x in batch])).to(device)
                        values, log_prob, _ = policy.evaluate_actions(obs_t, act_t, action_masks=mask_t)
                    else:
                        values, log_prob, _ = policy.evaluate_actions(obs_t, act_t)
                    values = values.reshape(-1)
                    adv = torch.clamp(ret_t - values.detach(), min=0.0, max=5.0)
                    lvl_t = torch.from_numpy(np.array([x[5] for x in batch], dtype=np.float32)).to(device)
                    adv = torch.maximum(adv, torch.where(lvl_t >= 5.0, torch.full_like(adv, 0.35), torch.zeros_like(adv)))
                    pg_loss = -(adv * log_prob).mean()
                    vf_loss = 0.25 * ((torch.clamp(ret_t - values, min=0.0)) ** 2).mean()
                    loss = self.sil_coef * (pg_loss + vf_loss)
                    policy.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    policy.optimizer.step()
                policy.set_training_mode(False)

        if self.eval_hook is not None and self.next_eval is not None and self.num_timesteps >= self.next_eval:
            self.eval_hook(self.num_timesteps)
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.eval_every


def build_lab_model(
    vec_env,
    *,
    algorithm: str,
    extractor: str,
    features_dim: int,
    gamma: float,
    ent_coef: float,
    learning_rate: float,
    lr_decay: bool,
    cosine_lr: bool = False,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    device: str,
    seed: int,
    lstm_hidden_size: int = 128,
    decouple_ac: bool = False,
):
    extractor_map = {
        "global": SmallDictExtractor64 if features_dim == 64 else SmallDictExtractor,
        "spatial": SpatialDictExtractor,
        "coord_spatial": CoordSpatialExtractor,
        "relational": RelationalSpatialExtractor,
        "simba_coord": SimBaCoordExtractor,
        "drc_plan": DeepPlanningConvExtractor,
    }
    if cosine_lr:
        lr = cosine_schedule(learning_rate)
    elif lr_decay:
        lr = linear_schedule(learning_rate)
    else:
        lr = learning_rate
    layers = [64, 32] if features_dim == 64 else [128, 64]
    policy_kwargs = {
        "features_extractor_class": extractor_map[extractor],
        "features_extractor_kwargs": {"features_dim": features_dim},
        "share_features_extractor": not decouple_ac,
        "net_arch": dict(pi=layers, vf=layers.copy()),
        "activation_fn": nn.ReLU,
    }
    common = dict(
        learning_rate=lr,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        device=device,
        seed=seed,
        verbose=0,
    )
    if algorithm == "ppo":
        return PPO("MultiInputPolicy", vec_env, **common)
    if algorithm == "maskable_ppo":
        from sb3_contrib import MaskablePPO
        return MaskablePPO("MultiInputPolicy", vec_env, **common)
    if algorithm == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        policy_kwargs["lstm_hidden_size"] = lstm_hidden_size
        policy_kwargs["n_lstm_layers"] = 1
        policy_kwargs["shared_lstm"] = False
        policy_kwargs["enable_critic_lstm"] = True
        return RecurrentPPO("MultiInputLstmPolicy", vec_env, **common)
    raise ValueError(f"Unknown lab algorithm: {algorithm}")


def train_lab(
    prefix: str,
    *,
    algorithm: str = "ppo",
    curriculum: str = "rehearsal",
    extractor: str = "global",
    dataset: str = "maze_v1",
    seed: int = 0,
    device: str = "cuda",
    total_timesteps: int | None = None,
    eval_every: int = 335_000,
    n_envs: int = 8,
    n_steps: int = PPO_ROLLOUT_STEPS,
    batch_size: int = 256,
    n_epochs: int = 4,
    learning_rate: float = 3e-4,
    lr_decay: bool = True,
    cosine_lr: bool = False,
    gamma: float = 0.99,
    ent_coef: float = 0.025,
    features_dim: int = 128,
    frame_stack: int = 1,
    inv_explore: bool = False,
    bebold: bool = False,
    d4_aug: bool = False,
    decouple_ac: bool = False,
    replay_prob: float = 0.40,
    sil: bool = False,
    exit_sil: bool = False,
    enemy_aware_shoot: bool = False,
    zpd_fullreach: bool = False,
    max_train_per_level: int | None = None,
):
    action_mask = algorithm == "maskable_ppo"
    recurrent = algorithm == "recurrent_ppo"
    if total_timesteps is None:
        total_timesteps = sum(s["timesteps"] for s in CURRICULUM_PLAN)
    block = n_envs * n_steps
    aligned_eval = max(block, math.ceil(eval_every / block) * block)
    aligned_total = max(block, math.ceil(total_timesteps / block) * block)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=OUTPUTS, prefix=f"{prefix}_run_"))
    print(
        f"Training {prefix} | algo={algorithm} curr={curriculum} ext={extractor} "
        f"fs={frame_stack} mask={action_mask} enemy_mask={enemy_aware_shoot} "
        f"bebold={bebold} inv_exp={inv_explore} d4={d4_aug} decouple={decouple_ac} "
        f"sil={sil} exit_sil={exit_sil} cosine_lr={cosine_lr} fullreach={zpd_fullreach} "
        f"replay={replay_prob} ent={ent_coef} n_envs={n_envs} on {device} "
        f"for {aligned_total:,} steps -> {directory}"
    )

    ds = Dataset(dataset)
    if curriculum == "rehearsal":
        sampler = RehearsalFrontierSampler(
            ds, seed=seed, replay_prob=replay_prob, max_per_level=max_train_per_level
        )
    elif curriculum == "zpd":
        sampler = ZPDFrontierSampler(
            ds, seed=seed, fullreach=zpd_fullreach, max_per_level=max_train_per_level
        )
    elif curriculum == "plr":
        sampler = PLRSampler(ds, seed=seed, max_per_level=max_train_per_level)
    elif curriculum in ("alp_gmm", "mixed"):
        sampler = DatasetCurriculumSampler(
            ds, mode=curriculum, seed=seed, max_per_level=max_train_per_level
        )
    else:
        raise ValueError(f"Unknown curriculum: {curriculum}")

    def make_sub(idx):
        def _init():
            env = LabSamplingEnv(
                ds,
                sampler,
                frame_stack=frame_stack,
                action_mask=action_mask,
                enemy_aware_shoot=enemy_aware_shoot,
                inv_explore=inv_explore,
                bebold=bebold,
                d4_aug=d4_aug,
                aug_seed=seed + idx * 97,
            )
            env.reset(seed=seed + idx * 1000)
            return env
        return _init

    base = DummyVecEnv([make_sub(i) for i in range(n_envs)])
    vec = VecNormalize(base, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=gamma)
    model = build_lab_model(
        vec,
        algorithm=algorithm,
        extractor=extractor,
        features_dim=features_dim,
        gamma=gamma,
        ent_coef=ent_coef,
        learning_rate=learning_rate,
        lr_decay=lr_decay,
        cosine_lr=cosine_lr,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        device=device,
        seed=seed,
        decouple_ac=decouple_ac,
    )
    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"  Policy parameters: {n_params:,}")

    report = {
        "config": {
            "algorithm": algorithm,
            "curriculum": curriculum,
            "extractor": extractor,
            "dataset": str(dataset),
            "seed": seed,
            "device": device,
            "gamma": gamma,
            "ent_coef": ent_coef,
            "learning_rate": learning_rate,
            "lr_decay": lr_decay,
            "n_envs": n_envs,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "features_dim": features_dim,
            "inv_explore": inv_explore,
            "bebold": bebold,
            "d4_aug": d4_aug,
            "decouple_ac": decouple_ac,
            "replay_prob": replay_prob,
            "sil": sil,
            "exit_sil": exit_sil,
            "cosine_lr": cosine_lr,
            "zpd_fullreach": zpd_fullreach,
            "max_train_per_level": max_train_per_level,
        },
        "frame_stack": frame_stack,
        "action_mask": action_mask,
        "enemy_aware_shoot": enemy_aware_shoot,
        "recurrent": recurrent,
        "parameters": n_params,
        "total_timesteps": aligned_total,
        "status": "running",
        "evaluations": [],
    }
    write_report(directory, report)

    state = {"best_score": None, "best_ckpt": None, "last_ckpt": None, "eval_idx": 0, "last_eval_step": 0}

    def run_eval(cur_steps: int):
        state["eval_idx"] += 1
        state["last_eval_step"] = int(cur_steps)
        val_eval = benchmark_dataset(
            model,
            dataset=ds,
            split="validation",
            frame_stack=frame_stack,
            action_mask=action_mask,
            enemy_aware_shoot=enemy_aware_shoot,
            recurrent=recurrent,
        )
        ov = val_eval["overall"]
        lvl_wrs = {int(k): v["win_rate"] for k, v in val_eval["per_level"].items()}
        if isinstance(sampler, (RehearsalFrontierSampler, ZPDFrontierSampler)):
            sampler.update_validation(lvl_wrs, cur_steps / aligned_total)

        score = (ov["win_rate"], ov["mean_spl"] or 0.0, ov["mean_return_raw"])
        ckpt = directory / f"eval_{state['eval_idx']}"
        ckpt.mkdir()
        model.save(ckpt / "model.zip")
        vec.save(ckpt / "vecnormalize.pkl")
        state["last_ckpt"] = ckpt
        if state["best_score"] is None or score >= state["best_score"]:
            state["best_score"] = score
            state["best_ckpt"] = ckpt

        snap = {
            "checkpoint": ckpt.name,
            "timesteps": int(cur_steps),
            "mean_win_rate": ov["win_rate"],
            "mean_spl": ov["mean_spl"],
            "mean_return_raw": ov["mean_return_raw"],
            "outcomes": ov["outcomes"],
            "level_win_rates": {str(k): v for k, v in sorted(lvl_wrs.items())},
            "sampled_levels": dict(sorted(sampler.sampled_levels.items())),
            "frontier": getattr(sampler, "frontier", None),
        }
        report["evaluations"].append(snap)
        write_report(directory, report)
        lvl_str = " ".join(f"L{k}:{v:.0%}" for k, v in sorted(lvl_wrs.items()))
        print(
            f"  step={cur_steps:>8,d} | val_win={ov['win_rate']:.1%} "
            f"SPL={ov['mean_spl']:.3f} ret={ov['mean_return_raw']:+.2f} | {lvl_str}"
        )

    continuous_learn = bool(cosine_lr or exit_sil)
    try:
        with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            callback = LabCallback(
                sampler=sampler,
                gamma=gamma,
                stream=stream,
                sil=sil,
                exit_sil=exit_sil,
                action_mask=action_mask,
                eval_hook=run_eval if continuous_learn else None,
                eval_every=aligned_eval if continuous_learn else None,
            )
            if continuous_learn:
                model.learn(total_timesteps=aligned_total, callback=callback, reset_num_timesteps=True)
                if state["last_eval_step"] < model.num_timesteps:
                    run_eval(model.num_timesteps)
            else:
                remaining = aligned_total
                while remaining > 0:
                    chunk = min(aligned_eval, remaining)
                    model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
                    remaining -= chunk
                    run_eval(model.num_timesteps)
    finally:
        vec.close()

    best_ckpt = state["best_ckpt"]
    ckpt = state["last_ckpt"]
    best_score = state["best_score"]

    publish_checkpoint(best_ckpt, directory / "best.zip")
    publish_checkpoint(ckpt, directory / "last.zip")
    publish_checkpoint(best_ckpt, directory / "final.zip")
    publish_file(directory / "final.zip", OUTPUTS / f"{prefix}_final.zip")

    report["best"] = best_ckpt.name
    report["last"] = ckpt.name
    report["best_val_win_rate"] = best_score[0]
    report["best_val_spl"] = best_score[1]
    report["status"] = "completed"
    write_report(directory, report)
    print(f"Completed {prefix}. Best={best_ckpt.name} val_win={best_score[0]:.1%} SPL={best_score[1]:.3f}")
    return directory / "final.zip"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Iterative RL research lab trainer")
    ap.add_argument("--name", required=True, help="Run prefix name")
    ap.add_argument("--algo", choices=("ppo", "maskable_ppo", "recurrent_ppo"), default="ppo")
    ap.add_argument("--curriculum", choices=("rehearsal", "zpd", "plr", "alp_gmm", "mixed"), default="rehearsal")
    ap.add_argument(
        "--extractor",
        choices=("global", "spatial", "coord_spatial", "relational", "simba_coord", "drc_plan"),
        default="global",
    )
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=335_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=PPO_ROLLOUT_STEPS)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-lr-decay", action="store_true")
    ap.add_argument("--cosine-lr", action="store_true")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.025)
    ap.add_argument("--features-dim", type=int, default=128)
    ap.add_argument("--frame-stack", type=int, default=1)
    ap.add_argument("--inv-explore", action="store_true")
    ap.add_argument("--bebold", action="store_true")
    ap.add_argument("--d4-aug", action="store_true")
    ap.add_argument("--decouple-ac", action="store_true")
    ap.add_argument("--replay-prob", type=float, default=0.40)
    ap.add_argument("--sil", action="store_true")
    ap.add_argument("--exit-sil", action="store_true")
    ap.add_argument("--enemy-aware-shoot", action="store_true")
    ap.add_argument("--zpd-fullreach", action="store_true")
    ap.add_argument("--max-train-per-level", type=int, default=None)
    args = ap.parse_args(argv)

    for seed in args.seed:
        prefix = f"{args.name}_{Path(args.dataset).name}_s{seed}"
        train_lab(
            prefix,
            algorithm=args.algo,
            curriculum=args.curriculum,
            extractor=args.extractor,
            dataset=args.dataset,
            seed=seed,
            device=args.device,
            total_timesteps=args.total_timesteps,
            eval_every=args.eval_every,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.lr,
            lr_decay=not args.no_lr_decay,
            cosine_lr=args.cosine_lr,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            features_dim=args.features_dim,
            frame_stack=args.frame_stack,
            inv_explore=args.inv_explore,
            bebold=args.bebold,
            d4_aug=args.d4_aug,
            decouple_ac=args.decouple_ac,
            replay_prob=args.replay_prob,
            sil=args.sil,
            exit_sil=args.exit_sil,
            enemy_aware_shoot=args.enemy_aware_shoot,
            zpd_fullreach=args.zpd_fullreach,
            max_train_per_level=args.max_train_per_level,
        )


if __name__ == "__main__":
    main()
