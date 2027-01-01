"""2025 SOTA Value-Based TD Trainer: PQN (ICLR 2025) + BTR Munchausen (ICML 2025) + HL-Gauss (ICML 2024).

Implements a pure value-based Temporal Difference algorithm family distinct from PPO/SPO:
- Parallelised Q-Network (Gallici et al., ICLR 2025): massively parallel rollouts + LayerNorm + SpectralNorm
  with NO target network and NO stale replay buffer, trained on exact online Q(lambda) returns.
- Beyond The Rainbow / Munchausen RL (Clark et al., ICML 2025): soft Boltzmann masked policy,
  Munchausen log-policy reward bonus, and soft next-state value bootstrapping.
- Distributional HL-Gauss Q-Head (Farebrother et al., ICML 2024) on 51 symlog-spaced bins.
- Optional D4-8x Pure-RL Best-Win Margin Anchoring (ExIt-Q): reinforces agent's own self-discovered wins.
"""

import argparse
import json
import math
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from mfm.config.training import CURRICULUM_PLAN, LOG_INTERVAL
from mfm.dataset.storage import Dataset
from mfm.env.wrappers import transform_batch_d4_torch
from mfm.evaluation.benchmark import benchmark_dataset
from mfm.paths import OUTPUTS
from mfm.training.callbacks import episode_metrics
from mfm.training.research_lab import LabSamplingEnv, ZPDFrontierSampler
from mfm.training.sota_rl import HLGaussSupport, _build_extractor
from mfm.training.trainer import publish_file, write_report


class DistributionalQNetwork(nn.Module):
    """PQN + BTR Distributional HL-Gauss Q-network with LayerNorm + SpectralNorm."""

    def __init__(
        self,
        obs_space: spaces.Dict,
        *,
        extractor: str = "spectral_drc",
        features_dim: int = 128,
        num_bins: int = 51,
        n_actions: int = 10,
    ):
        super().__init__()
        self.extractor_name = extractor
        self.features_dim = int(features_dim)
        self.num_bins = int(num_bins)
        self.n_actions = int(n_actions)
        self.hl_gauss = HLGaussSupport(num_bins=num_bins)

        self.encoder = _build_extractor(extractor, obs_space, features_dim=features_dim)
        self.q_head = nn.Sequential(
            spectral_norm(nn.Linear(features_dim, 128)),
            nn.LayerNorm(128),
            nn.ReLU(),
            spectral_norm(nn.Linear(128, 128)),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, n_actions * num_bins),
        )

    def forward(self, obs_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(obs_dict)
        logits = self.q_head(feat).view(-1, self.n_actions, self.num_bins)
        q_vals = self.hl_gauss.expected_value(logits)
        return logits, q_vals


def _masked_boltzmann(q_vals: torch.Tensor, masks: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    m = masks.bool()
    scaled = (q_vals / max(1e-4, float(tau))).masked_fill(~m, -1e9)
    log_pi = F.log_softmax(scaled, dim=-1)
    pi = torch.exp(log_pi) * m.float()
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return pi, log_pi


class SOTAPQNAdapter:
    """Inference wrapper for PQN-Munchausen compatible with benchmark.py and D4-TTA."""

    def __init__(self, net: DistributionalQNetwork, *, device: str = "cpu", tau: float = 0.05):
        self.net = net.to(device)
        self.net.eval()
        self.device = torch.device(device)
        self.tau = float(tau)
        self.recurrent = False

    @torch.no_grad()
    def predict_probs(self, obs: dict, *, state=None, episode_start=None, action_masks=None):
        vis = torch.as_tensor(obs["visual"], dtype=torch.float32, device=self.device)
        vec = torch.as_tensor(obs["vector"], dtype=torch.float32, device=self.device)
        if vis.ndim == 3:
            vis = vis.unsqueeze(0)
        if vec.ndim == 1:
            vec = vec.unsqueeze(0)
        _, q_vals = self.net({"visual": vis, "vector": vec})
        if action_masks is None:
            m = torch.ones((1, 10), dtype=torch.bool, device=self.device)
        else:
            m = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device).view(1, 10)
        pi, _ = _masked_boltzmann(q_vals, m, tau=self.tau)
        return pi.squeeze(0).cpu().numpy(), None

    @torch.no_grad()
    def predict(self, obs: dict, state=None, episode_start=None, action_masks=None, deterministic: bool = True):
        vis = torch.as_tensor(obs["visual"], dtype=torch.float32, device=self.device)
        vec = torch.as_tensor(obs["vector"], dtype=torch.float32, device=self.device)
        if vis.ndim == 3:
            vis = vis.unsqueeze(0)
        if vec.ndim == 1:
            vec = vec.unsqueeze(0)
        _, q_vals = self.net({"visual": vis, "vector": vec})
        if action_masks is not None:
            m = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device).view(1, 10)
            q_vals = q_vals.masked_fill(~m, -1e9)
        if deterministic:
            return int(torch.argmax(q_vals, dim=-1).item()), None
        pi, _ = _masked_boltzmann(q_vals, torch.ones((1, 10), dtype=torch.bool, device=self.device) if action_masks is None else m, tau=self.tau)
        p = pi.squeeze(0).cpu().numpy()
        return int(np.random.choice(len(p), p=p / max(1e-8, p.sum()))), None


def save_sota_pqn_checkpoint(path: Path, net: DistributionalQNetwork, meta: dict):
    payload = {
        "kind": "SOTA_PQN",
        "meta": meta,
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    torch.save(payload, path)


def load_sota_pqn_checkpoint(path: Path, device: str = "cpu") -> SOTAPQNAdapter:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["meta"]
    fs = int(meta.get("frame_stack", 1))
    obs_space = spaces.Dict(
        {
            "visual": spaces.Box(0.0, 1.0, shape=(16 * fs, 9, 9), dtype=np.float32),
            "vector": spaces.Box(-1.0, 1.0, shape=(15 * fs,), dtype=np.float32),
        }
    )
    net = DistributionalQNetwork(
        obs_space,
        extractor=meta["extractor"],
        features_dim=int(meta.get("features_dim", 128)),
        num_bins=int(meta.get("num_bins", 51)),
    )
    net.load_state_dict(payload["state_dict"])
    return SOTAPQNAdapter(net, device=device, tau=float(meta.get("munchausen_tau", 0.05)))


def train_pqn_btr(
    prefix: str,
    *,
    extractor: str = "spectral_drc",
    dataset: str = "maze_v1",
    seed: int = 0,
    device: str = "cuda",
    total_timesteps: int | None = None,
    eval_every: int = 335_000,
    n_envs: int = 16,
    n_steps: int = 64,
    batch_size: int = 256,
    n_epochs: int = 4,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    gamma: float = 0.99,
    td_lambda: float = 0.85,
    munchausen_alpha: float = 0.9,
    munchausen_tau: float = 0.05,
    eps_start: float = 0.30,
    eps_end: float = 0.02,
    frame_stack: int = 4,
    features_dim: int = 128,
    num_bins: int = 51,
    bebold: bool = True,
    d4_aug: bool = True,
    enemy_aware_shoot: bool = True,
    zpd_fullreach: bool = True,
    exit_q: bool = True,
    max_train_per_level: int | None = None,
):
    if total_timesteps is None:
        total_timesteps = sum(s["timesteps"] for s in CURRICULUM_PLAN)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    block = n_envs * n_steps
    n_iters = max(1, math.ceil(total_timesteps / block))
    aligned_total = n_iters * block
    eval_iters = max(1, math.ceil(eval_every / block))

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=OUTPUTS, prefix=f"{prefix}_run_"))
    print(
        f"Training SOTA PQN-BTR {prefix} | ext={extractor} fs={frame_stack} n_envs={n_envs} "
        f"q_lambda={td_lambda} munch_a={munchausen_alpha} tau={munchausen_tau} hl_gauss={num_bins} "
        f"d4={d4_aug} exit_q={exit_q} on {dev} for {aligned_total:,} steps -> {directory}"
    )

    ds = Dataset(dataset)
    sampler = ZPDFrontierSampler(ds, seed=seed, fullreach=zpd_fullreach, max_per_level=max_train_per_level)
    envs = [
        LabSamplingEnv(
            ds,
            sampler,
            frame_stack=frame_stack,
            action_mask=True,
            enemy_aware_shoot=enemy_aware_shoot,
            bebold=bebold,
            d4_aug=d4_aug,
            aug_seed=seed + i * 97,
        )
        for i in range(n_envs)
    ]

    obs_space = envs[0].observation_space
    net = DistributionalQNetwork(
        obs_space, extractor=extractor, features_dim=features_dim, num_bins=num_bins
    ).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  Q-Network parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay, eps=1e-5)
    ckpt_meta = {
        "algorithm": "sota_pqn",
        "extractor": extractor,
        "features_dim": features_dim,
        "num_bins": num_bins,
        "frame_stack": frame_stack,
        "munchausen_tau": munchausen_tau,
        "action_mask": True,
        "enemy_aware_shoot": enemy_aware_shoot,
    }
    report = {
        "config": {
            **ckpt_meta,
            "dataset": str(dataset),
            "seed": seed,
            "device": str(dev),
            "n_envs": n_envs,
            "n_steps": n_steps,
            "td_lambda": td_lambda,
            "munchausen_alpha": munchausen_alpha,
            "d4_aug": d4_aug,
            "exit_q": exit_q,
            "max_train_per_level": max_train_per_level,
        },
        "frame_stack": frame_stack,
        "action_mask": True,
        "enemy_aware_shoot": enemy_aware_shoot,
        "recurrent": False,
        "parameters": n_params,
        "total_timesteps": aligned_total,
        "status": "running",
        "evaluations": [],
    }
    write_report(directory, report)

    cur_obs = []
    cur_masks = []
    for i, env in enumerate(envs):
        o, _ = env.reset(seed=seed + i * 1000)
        cur_obs.append(o)
        cur_masks.append(env.action_masks())

    vis_shape = obs_space["visual"].shape
    vec_shape = obs_space["vector"].shape
    buf_vis = np.zeros((n_steps, n_envs, *vis_shape), dtype=np.float32)
    buf_vec = np.zeros((n_steps, n_envs, *vec_shape), dtype=np.float32)
    buf_masks = np.zeros((n_steps, n_envs, 10), dtype=bool)
    buf_acts = np.zeros((n_steps, n_envs), dtype=np.int64)
    buf_rews = np.zeros((n_steps, n_envs), dtype=np.float32)
    buf_term = np.zeros((n_steps, n_envs), dtype=np.float32)
    buf_vsoft = np.zeros((n_steps, n_envs), dtype=np.float32)

    ep_traj = [[] for _ in range(n_envs)]
    best_wins = {}
    best_wins_by_level = {lvl: [] for lvl in range(1, 10)}
    sil_rng = np.random.RandomState(seed)

    recent = []
    global_step = 0
    next_log = LOG_INTERVAL
    eval_idx = 0
    best_score = None
    best_ckpt_path = None
    last_ckpt_path = None

    def run_eval(cur_steps: int):
        nonlocal eval_idx, best_score, best_ckpt_path, last_ckpt_path
        eval_idx += 1
        adapter = SOTAPQNAdapter(net, device=str(dev), tau=munchausen_tau)
        val_eval = benchmark_dataset(
            adapter,
            dataset=ds,
            split="validation",
            frame_stack=frame_stack,
            action_mask=True,
            enemy_aware_shoot=enemy_aware_shoot,
        )
        ov = val_eval["overall"]
        lvl_wrs = {int(k): v["win_rate"] for k, v in val_eval["per_level"].items()}
        sampler.update_validation(lvl_wrs, cur_steps / aligned_total)
        score = (ov["win_rate"], ov["mean_spl"] or 0.0, ov["mean_return_raw"])

        ckpt_dir = directory / f"eval_{eval_idx}"
        ckpt_dir.mkdir(exist_ok=True)
        ckpt_file = ckpt_dir / "model.pt"
        save_sota_pqn_checkpoint(ckpt_file, net, ckpt_meta)
        last_ckpt_path = ckpt_file
        if best_score is None or score >= best_score:
            best_score = score
            best_ckpt_path = ckpt_file

        snap = {
            "checkpoint": ckpt_dir.name,
            "timesteps": int(cur_steps),
            "mean_win_rate": ov["win_rate"],
            "mean_spl": ov["mean_spl"],
            "mean_return_raw": ov["mean_return_raw"],
            "outcomes": ov["outcomes"],
            "level_win_rates": {str(k): v for k, v in sorted(lvl_wrs.items())},
            "sampled_levels": dict(sorted(sampler.sampled_levels.items())),
            "frontier": sampler.frontier,
        }
        report["evaluations"].append(snap)
        write_report(directory, report)
        lvl_str = " ".join(f"L{k}:{v:.0%}" for k, v in sorted(lvl_wrs.items()))
        print(
            f"  step={cur_steps:>8,d} | val_win={ov['win_rate']:.1%} "
            f"SPL={ov['mean_spl']:.3f} ret={ov['mean_return_raw']:+.2f} | {lvl_str}"
        )

    try:
        with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            for it in range(1, n_iters + 1):
                progress = (it - 1) / max(1, n_iters)
                cos_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
                cur_lr = learning_rate * cos_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                eps = eps_end + (eps_start - eps_end) * max(0.0, 1.0 - progress / 0.80)

                net.eval()
                for t in range(n_steps):
                    vis_b = np.stack([o["visual"] for o in cur_obs])
                    vec_b = np.stack([o["vector"] for o in cur_obs])
                    mask_b = np.stack(cur_masks)
                    buf_vis[t] = vis_b
                    buf_vec[t] = vec_b
                    buf_masks[t] = mask_b

                    with torch.no_grad():
                        obs_t = {
                            "visual": torch.from_numpy(vis_b).to(dev),
                            "vector": torch.from_numpy(vec_b).to(dev),
                        }
                        masks_t = torch.from_numpy(mask_b).to(dev)
                        _, q_vals = net(obs_t)
                        pi, log_pi = _masked_boltzmann(q_vals, masks_t, tau=munchausen_tau)
                        # Soft state value V_soft(s) = sum_a pi(a|s) (Q(s,a) - tau log pi(a|s))
                        v_soft = (pi * (q_vals - munchausen_tau * log_pi.clamp(min=-20.0))).sum(dim=-1)
                        buf_vsoft[t] = v_soft.cpu().numpy()

                        q_masked = q_vals.masked_fill(~masks_t, -1e9)
                        greedy = torch.argmax(q_masked, dim=-1).cpu().numpy()
                        log_pi_np = log_pi.cpu().numpy()

                    acts_np = np.zeros(n_envs, dtype=np.int64)
                    for i in range(n_envs):
                        if random.random() < eps:
                            valid = np.flatnonzero(mask_b[i])
                            acts_np[i] = int(valid[random.randrange(len(valid))])
                        else:
                            acts_np[i] = int(greedy[i])
                    buf_acts[t] = acts_np

                    for i, env in enumerate(envs):
                        a_i = int(acts_np[i])
                        o_next, r_i, term, trunc, info = env.step(a_i)
                        done = bool(term or trunc)
                        # Munchausen reward augmentation (BTR ICML 2025): r + alpha * clip(tau * log_pi, -1, 0)
                        m_bonus = munchausen_alpha * float(np.clip(munchausen_tau * log_pi_np[i, a_i], -1.0, 0.0))
                        buf_rews[t, i] = float(r_i) + m_bonus
                        buf_term[t, i] = 1.0 if done else 0.0

                        if exit_q:
                            m_copy = mask_b[i].copy()
                            m_copy[a_i] = True
                            ep_traj[i].append((
                                vis_b[i].astype(np.float16, copy=True),
                                vec_b[i].astype(np.float32, copy=True),
                                a_i,
                                m_copy,
                                float(r_i),
                            ))

                        if done:
                            rec = episode_metrics(info)
                            rec.update(timestep=int(global_step + i + 1))
                            recent.append(rec)
                            if len(recent) > 100:
                                recent.pop(0)
                            stream.write(json.dumps(rec) + "\n")

                            if exit_q and info.get("win") and ep_traj[i]:
                                sid = info.get("scenario_id") or "L01_S0000"
                                lvl = int(sid.split("_")[0][1:]) if sid.startswith("L") else 1
                                g_ret = 0.0
                                ep_items = []
                                for v_im, v_vc, ac, mk, rw in reversed(ep_traj[i]):
                                    g_ret = rw + gamma * g_ret
                                    ep_items.append((v_im, v_vc, ac, mk, float(g_ret)))
                                ep_items.reverse()
                                rank = (int(info.get("steps", len(ep_items))), -float(info.get("total_reward", 0.0)))
                                prev = best_wins.get(sid)
                                if prev is None:
                                    best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                                    best_wins_by_level[lvl].append(sid)
                                elif rank <= (prev[0], prev[1]):
                                    best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                            ep_traj[i].clear()
                            o_next, _ = env.reset()
                        cur_obs[i] = o_next
                        cur_masks[i] = env.action_masks()
                    global_step += n_envs

                # Bootstrap final soft value for exact online Q(lambda) targets (PQN ICLR 2025)
                with torch.no_grad():
                    obs_last = {
                        "visual": torch.from_numpy(np.stack([o["visual"] for o in cur_obs])).to(dev),
                        "vector": torch.from_numpy(np.stack([o["vector"] for o in cur_obs])).to(dev),
                    }
                    m_last = torch.from_numpy(np.stack(cur_masks)).to(dev)
                    _, q_last = net(obs_last)
                    pi_l, log_pi_l = _masked_boltzmann(q_last, m_last, tau=munchausen_tau)
                    v_last = (pi_l * (q_last - munchausen_tau * log_pi_l.clamp(min=-20.0))).sum(dim=-1).cpu().numpy()

                q_targets = np.zeros((n_steps, n_envs), dtype=np.float32)
                lam_ret = v_last.copy()
                for t in reversed(range(n_steps)):
                    non_term = 1.0 - buf_term[t]
                    next_v = v_last if t == n_steps - 1 else buf_vsoft[t + 1]
                    lam_ret = buf_rews[t] + gamma * non_term * ((1.0 - td_lambda) * next_v + td_lambda * lam_ret)
                    q_targets[t] = lam_ret

                # PQN HL-Gauss TD update
                net.train()
                flat_n = n_steps * n_envs
                f_vis = buf_vis.reshape(flat_n, *vis_shape)
                f_vec = buf_vec.reshape(flat_n, *vec_shape)
                f_acts = buf_acts.reshape(flat_n)
                f_tgts = q_targets.reshape(flat_n)
                for _ in range(n_epochs):
                    perm = np.random.permutation(flat_n)
                    for start in range(0, flat_n, batch_size):
                        idx = perm[start : start + batch_size]
                        obs_mb = {
                            "visual": torch.from_numpy(f_vis[idx]).to(dev),
                            "vector": torch.from_numpy(f_vec[idx]).to(dev),
                        }
                        a_t = torch.from_numpy(f_acts[idx]).to(dev)
                        y_t = torch.from_numpy(f_tgts[idx]).to(dev)
                        logits, _ = net(obs_mb)
                        chosen_logits = logits[torch.arange(len(idx), device=dev), a_t]
                        loss = net.hl_gauss.loss(chosen_logits, y_t)
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        optimizer.step()

                # D4-8x Pure-RL Self-Imitation Q-Anchoring (ExIt-Q: DQfD-style margin + HL-Gauss on own wins)
                if exit_q:
                    active_lvls = [l for l, sids in best_wins_by_level.items() if sids]
                    total_items = sum(len(best_wins[s][3]) for l in active_lvls for s in best_wins_by_level[l])
                    if active_lvls and total_items >= batch_size:
                        lvl_w = np.array([float(l) ** 2.2 for l in active_lvls], dtype=np.float64)
                        lvl_w /= lvl_w.sum()
                        for _ in range(4):
                            chosen_lvls = sil_rng.choice(active_lvls, size=batch_size, p=lvl_w, replace=True)
                            batch = []
                            for lv in chosen_lvls:
                                sids = best_wins_by_level[int(lv)]
                                sid = sids[int(sil_rng.randint(len(sids)))]
                                traj = best_wins[sid][3]
                                batch.append(traj[int(sil_rng.randint(len(traj)))])
                            vis_t = torch.from_numpy(np.stack([x[0] for x in batch]).astype(np.float32)).to(dev)
                            vec_t = torch.from_numpy(np.stack([x[1] for x in batch])).to(dev)
                            act_t = torch.from_numpy(np.array([x[2] for x in batch], dtype=np.int64)).to(dev)
                            mask_t = torch.from_numpy(np.stack([x[3] for x in batch])).to(dev)
                            ret_t = torch.from_numpy(np.array([x[4] for x in batch], dtype=np.float32)).to(dev)
                            if d4_aug:
                                sym_ids = torch.randint(0, 8, (batch_size,), device=dev)
                                vis_t, vec_t, act_t, mask_t = transform_batch_d4_torch(
                                    vis_t, vec_t, act_t, mask_t, sym_ids
                                )
                            logits, q_vals = net({"visual": vis_t, "vector": vec_t})
                            chosen_logits = logits[torch.arange(batch_size, device=dev), act_t]
                            td_win_loss = net.hl_gauss.loss(chosen_logits, ret_t)
                            # Masked large-margin imitation loss pushing self-discovered winning action above others
                            margin = torch.full_like(q_vals, 0.8)
                            margin[torch.arange(batch_size, device=dev), act_t] = 0.0
                            q_plus_m = (q_vals + margin).masked_fill(~mask_t, -1e9)
                            q_act = q_vals.gather(1, act_t.unsqueeze(1)).squeeze(1)
                            margin_loss = (q_plus_m.max(dim=1).values - q_act).clamp(min=0.0).mean()
                            loss = 0.4 * td_win_loss + 0.35 * margin_loss
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                            optimizer.step()

                if global_step >= next_log and recent:
                    next_log = global_step + LOG_INTERVAL
                    outcomes = Counter(r["outcome"] for r in recent)
                    raw = float(np.mean([r["episode_return_raw"] for r in recent]))
                    hi = " ".join(f"L{l}:{len(best_wins_by_level[l])}" for l in (7, 8, 9))
                    print(
                        f"  step={global_step:>8,d} eps={eps:.2f} lr={cur_lr:.1e} raw={raw:+6.2f} "
                        f"outcomes={dict(outcomes)} exit_archive={len(best_wins)}({hi})"
                    )
                    stream.flush()

                if it % eval_iters == 0 or it == n_iters:
                    run_eval(global_step)
    finally:
        for env in envs:
            env.close()

    publish_file(best_ckpt_path, directory / "best.pt")
    publish_file(last_ckpt_path, directory / "last.pt")
    publish_file(best_ckpt_path, directory / "final.pt")
    publish_file(best_ckpt_path, OUTPUTS / f"{prefix}_final.pt")

    report["best"] = best_ckpt_path.parent.name
    report["last"] = last_ckpt_path.parent.name
    report["best_val_win_rate"] = best_score[0]
    report["best_val_spl"] = best_score[1]
    report["status"] = "completed"
    write_report(directory, report)
    print(f"Completed SOTA PQN-BTR {prefix}. Best={report['best']} val_win={best_score[0]:.1%} SPL={best_score[1]:.3f}")
    return directory / "final.pt"


def main(argv=None):
    ap = argparse.ArgumentParser(description="2025 SOTA PQN + BTR Munchausen + HL-Gauss trainer")
    ap.add_argument("--name", required=True)
    ap.add_argument("--extractor", choices=("spectral_drc", "drc_plan", "coord_spatial", "simbav2_coord"), default="spectral_drc")
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=335_000)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frame-stack", type=int, default=4)
    ap.add_argument("--no-exit-q", action="store_true")
    ap.add_argument("--max-train-per-level", type=int, default=None)
    args = ap.parse_args(argv)

    for seed in args.seed:
        prefix = f"{args.name}_{Path(args.dataset).name}_s{seed}"
        train_pqn_btr(
            prefix,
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
            frame_stack=args.frame_stack,
            exit_q=not args.no_exit_q,
            max_train_per_level=args.max_train_per_level,
        )


if __name__ == "__main__":
    main()
