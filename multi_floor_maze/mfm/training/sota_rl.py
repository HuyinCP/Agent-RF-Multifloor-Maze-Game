"""2024–2025 SOTA Pure RL trainer: SPO + HL-Gauss Symlog Critic + Unimix + SimBaV2 + Recurrent GRU + D4-8x ExIt-SIL.

Implements modern SOTA RL advances in clean, modular PyTorch:
- Simple Policy Optimization (SPO, Xie et al., ICML 2025): smooth quadratic TV-penalized surrogate
- HL-Gauss Categorical Value Function (Farebrother et al., ICML 2024) on Symlog bins (Hafner et al., Nature 2025)
- Unimix Masked Categorical Policy (1% valid-action uniform floor, DreamerV3) + Percentile Return Scaling
- SimBaV2 Hyperspherical Normalization with post-step weight projection (Lee et al., ICML 2025 Spotlight)
- Deep Repeated Conv Planning (Bush et al., ICLR 2025 Oral) + optional Episodic GRU memory for 3-floor POMDP
- Full D4 8x Symmetrized ExIt-SIL (100% Pure RL per-scenario shortest-win self-distillation, ZERO external demos)
- AdamW weight decay + true global Cosine LR + Polyak EMA policy tracking
"""

import argparse
import copy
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

from mfm.config.training import CURRICULUM_PLAN, LOG_INTERVAL
from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.wrappers import (
    D4_SYMMETRIES,
    transform_batch_d4_torch,
)
from mfm.evaluation.benchmark import benchmark_dataset
from mfm.models.advanced_extractors import (
    CoordSpatialExtractor,
    DeepPlanningConvExtractor,
    RelationalSpatialExtractor,
    SimBaCoordExtractor,
    SimBaV2CoordExtractor,
    SpectralDRCExtractor,
)
from mfm.paths import OUTPUTS
from mfm.training.callbacks import episode_metrics
from mfm.training.research_lab import LabSamplingEnv, ZPDFrontierSampler
from mfm.training.trainer import publish_file, write_report


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class HLGaussSupport(nn.Module):
    """51-bin Symlog HL-Gauss categorical value head helper (Farebrother ICML 2024 + DreamerV3)."""

    def __init__(self, num_bins: int = 51, v_min: float = -5.0, v_max: float = 5.0, sigma_ratio: float = 0.75):
        super().__init__()
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        bin_width = (v_max - v_min) / (num_bins - 1)
        self.sigma = float(sigma_ratio * bin_width)
        centers = torch.linspace(v_min, v_max, num_bins)
        edges = torch.linspace(v_min - 0.5 * bin_width, v_max + 0.5 * bin_width, num_bins + 1)
        self.register_buffer("centers", centers)
        self.register_buffer("symexp_centers", symexp(centers))
        self.register_buffer("edges", edges)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return (probs * self.symexp_centers).sum(dim=-1)

    def loss(self, logits: torch.Tensor, scalar_targets: torch.Tensor) -> torch.Tensor:
        y = symlog(scalar_targets).clamp(self.v_min, self.v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y) / (self.sigma * math.sqrt(2.0))))
        target_probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-8)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()


def masked_unimix_probs(logits: torch.Tensor, masks: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Compute strictly masked categorical probabilities with DreamerV3 Unimix floor over valid actions."""
    masks_bool = masks.bool()
    masked = logits.masked_fill(~masks_bool, -1e9)
    raw = F.softmax(masked, dim=-1) * masks_bool.float()
    raw = raw / raw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    if unimix > 0.0:
        valid_cnt = masks_bool.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        unif = masks_bool.float() / valid_cnt
        probs = (1.0 - unimix) * raw + unimix * unif
        probs = probs * masks_bool.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs
    return raw


def _build_extractor(name: str, obs_space: spaces.Dict, features_dim: int = 128) -> nn.Module:
    ext_map = {
        "coord_spatial": CoordSpatialExtractor,
        "relational": RelationalSpatialExtractor,
        "simba_coord": SimBaCoordExtractor,
        "simbav2_coord": SimBaV2CoordExtractor,
        "drc_plan": DeepPlanningConvExtractor,
        "spectral_drc": SpectralDRCExtractor,
    }
    if name not in ext_map:
        raise ValueError(f"Unknown SOTA extractor: {name}")
    return ext_map[name](obs_space, features_dim=features_dim)


class SOTASPONetwork(nn.Module):
    """Decoupled Actor-Critic with HL-Gauss Symlog Critic and optional Episodic GRU memory."""

    def __init__(
        self,
        obs_space: spaces.Dict,
        *,
        extractor: str = "drc_plan",
        features_dim: int = 128,
        num_bins: int = 51,
        recurrent_gru: bool = False,
        unimix: float = 0.01,
    ):
        super().__init__()
        self.extractor_name = extractor
        self.features_dim = int(features_dim)
        self.recurrent_gru = bool(recurrent_gru)
        self.unimix = float(unimix)
        self.hl_gauss = HLGaussSupport(num_bins=num_bins)

        self.pi_encoder = _build_extractor(extractor, obs_space, features_dim=features_dim)
        self.vf_encoder = _build_extractor(extractor, obs_space, features_dim=features_dim)

        if self.recurrent_gru:
            self.pi_gru = nn.GRU(features_dim, features_dim, batch_first=True)
            self.vf_gru = nn.GRU(features_dim, features_dim, batch_first=True)
        else:
            self.pi_gru = None
            self.vf_gru = None

        self.pi_head = nn.Sequential(
            nn.Linear(features_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        self.vf_head = nn.Sequential(
            nn.Linear(features_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_bins),
        )

    def init_hidden(self, batch_size: int, device: torch.device):
        if not self.recurrent_gru:
            return None
        h_pi = torch.zeros(1, batch_size, self.features_dim, device=device)
        h_vf = torch.zeros(1, batch_size, self.features_dim, device=device)
        return (h_pi, h_vf)

    @torch.no_grad()
    def project_weights_(self):
        if hasattr(self.pi_encoder, "project_weights_"):
            self.pi_encoder.project_weights_()
        if hasattr(self.vf_encoder, "project_weights_"):
            self.vf_encoder.project_weights_()

    def forward_step(self, obs_dict: dict, hidden=None):
        """Single-step forward pass: obs tensors of shape (B, ...)."""
        pi_feat = self.pi_encoder(obs_dict)
        vf_feat = self.vf_encoder(obs_dict)
        next_hidden = None
        if self.recurrent_gru:
            if hidden is None:
                hidden = self.init_hidden(pi_feat.shape[0], pi_feat.device)
            h_pi, h_vf = hidden
            pi_out, h_pi_new = self.pi_gru(pi_feat.unsqueeze(1), h_pi)
            vf_out, h_vf_new = self.vf_gru(vf_feat.unsqueeze(1), h_vf)
            pi_feat = pi_out.squeeze(1)
            vf_feat = vf_out.squeeze(1)
            next_hidden = (h_pi_new, h_vf_new)
        return self.pi_head(pi_feat), self.vf_head(vf_feat), next_hidden

    def forward_sequence(self, vis_seq: torch.Tensor, vec_seq: torch.Tensor, done_seq: torch.Tensor, hidden):
        """Sequence forward pass for recurrent BPTT: (B, T, ...), resetting hidden at done_seq[:, t] == 1."""
        b, t = vis_seq.shape[0], vis_seq.shape[1]
        flat_obs = {
            "visual": vis_seq.reshape(b * t, *vis_seq.shape[2:]),
            "vector": vec_seq.reshape(b * t, *vec_seq.shape[2:]),
        }
        pi_f = self.pi_encoder(flat_obs).view(b, t, self.features_dim)
        vf_f = self.vf_encoder(flat_obs).view(b, t, self.features_dim)
        h_pi, h_vf = hidden
        pi_outs, vf_outs = [], []
        for step in range(t):
            # Reset hidden state when the previous step ended an episode
            keep = (1.0 - done_seq[:, step]).view(1, b, 1)
            h_pi = h_pi * keep
            h_vf = h_vf * keep
            po, h_pi = self.pi_gru(pi_f[:, step : step + 1, :], h_pi)
            vo, h_vf = self.vf_gru(vf_f[:, step : step + 1, :], h_vf)
            pi_outs.append(po)
            vf_outs.append(vo)
        pi_seq = torch.cat(pi_outs, dim=1)
        vf_seq = torch.cat(vf_outs, dim=1)
        return self.pi_head(pi_seq), self.vf_head(vf_seq)


class SOTASPOAdapter:
    """Inference wrapper compatible with mfm.evaluation.benchmark and D4-TTA."""

    def __init__(self, net: SOTASPONetwork, *, device: str = "cpu", unimix: float = 0.0):
        self.net = net.to(device)
        self.net.eval()
        self.device = torch.device(device)
        self.unimix = float(unimix)
        self.recurrent = bool(net.recurrent_gru)

    def _to_tensor_obs(self, obs: dict) -> dict:
        vis = torch.as_tensor(obs["visual"], dtype=torch.float32, device=self.device)
        vec = torch.as_tensor(obs["vector"], dtype=torch.float32, device=self.device)
        if vis.ndim == 3:
            vis = vis.unsqueeze(0)
        if vec.ndim == 1:
            vec = vec.unsqueeze(0)
        return {"visual": vis, "vector": vec}

    @torch.no_grad()
    def predict_probs(self, obs: dict, *, state=None, episode_start=None, action_masks=None):
        obs_t = self._to_tensor_obs(obs)
        if self.recurrent:
            if state is None or (episode_start is not None and bool(np.asarray(episode_start).any())):
                state = self.net.init_hidden(1, self.device)
        logits, _, next_state = self.net.forward_step(obs_t, state)
        if action_masks is None:
            masks_t = torch.ones((1, 10), dtype=torch.bool, device=self.device)
        else:
            masks_t = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device).view(1, 10)
        probs = masked_unimix_probs(logits, masks_t, unimix=self.unimix).squeeze(0).cpu().numpy()
        return probs, next_state

    @torch.no_grad()
    def predict(self, obs: dict, state=None, episode_start=None, action_masks=None, deterministic: bool = True):
        probs, next_state = self.predict_probs(
            obs, state=state, episode_start=episode_start, action_masks=action_masks
        )
        if deterministic:
            action = int(np.argmax(probs))
        else:
            p = probs / max(1e-8, probs.sum())
            action = int(np.random.choice(len(p), p=p))
        return action, next_state


def save_sota_spo_checkpoint(path: Path, net: SOTASPONetwork, meta: dict):
    payload = {
        "kind": "SOTA_SPO",
        "meta": meta,
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    torch.save(payload, path)


def load_sota_spo_checkpoint(path: Path, device: str = "cpu") -> SOTASPOAdapter:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["meta"]
    fs = int(meta.get("frame_stack", 1))
    obs_space = spaces.Dict(
        {
            "visual": spaces.Box(0.0, 1.0, shape=(16 * fs, 9, 9), dtype=np.float32),
            "vector": spaces.Box(-1.0, 1.0, shape=(15 * fs,), dtype=np.float32),
        }
    )
    net = SOTASPONetwork(
        obs_space,
        extractor=meta["extractor"],
        features_dim=int(meta.get("features_dim", 128)),
        num_bins=int(meta.get("num_bins", 51)),
        recurrent_gru=bool(meta.get("recurrent_gru", False)),
        unimix=float(meta.get("unimix", 0.01)),
    )
    net.load_state_dict(payload["state_dict"])
    return SOTASPOAdapter(net, device=device, unimix=0.0)


def _transform_episode_d4_torch(vis_seq, vec_seq, act_seq, mask_seq, sym_idx: int):
    """Apply ONE consistent D4 symmetry across an entire episode sequence for recurrent GRU ExIt-SIL."""
    if sym_idx == 0:
        return vis_seq, vec_seq, act_seq, mask_seq
    sym_ids = torch.full((vis_seq.shape[0],), int(sym_idx), dtype=torch.long, device=vis_seq.device)
    return transform_batch_d4_torch(vis_seq, vec_seq, act_seq, mask_seq, sym_ids)


class PercentileScaler:
    """DreamerV3 p5–p95 EMA return scale for robust advantage scaling."""

    def __init__(self, decay: float = 0.99):
        self.decay = float(decay)
        self.low = None
        self.high = None

    def update(self, values: np.ndarray) -> float:
        lo = float(np.percentile(values, 5))
        hi = float(np.percentile(values, 95))
        if self.low is None:
            self.low, self.high = lo, hi
        else:
            self.low = self.decay * self.low + (1.0 - self.decay) * lo
            self.high = self.decay * self.high + (1.0 - self.decay) * hi
        return max(1.0, self.high - self.low)


def train_sota_spo(
    prefix: str,
    *,
    extractor: str = "drc_plan",
    dataset: str = "maze_v1",
    seed: int = 0,
    device: str = "cuda",
    total_timesteps: int | None = None,
    eval_every: int = 335_000,
    n_envs: int = 8,
    n_steps: int = 512,
    batch_size: int = 256,
    n_epochs: int = 4,
    learning_rate: float = 3e-4,
    min_lr_ratio: float = 0.08,
    weight_decay: float = 1e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    spo_eps: float = 0.2,
    ent_coef: float = 0.02,
    vf_coef: float = 0.5,
    unimix: float = 0.01,
    features_dim: int = 128,
    num_bins: int = 51,
    frame_stack: int = 4,
    recurrent_gru: bool = False,
    bebold: bool = True,
    d4_aug: bool = True,
    enemy_aware_shoot: bool = True,
    zpd_fullreach: bool = True,
    exit_sil: bool = True,
    sil_updates: int = 12,
    sil_coef: float = 0.35,
    ema_tau: float = 0.92,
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
        f"Training SOTA SPO {prefix} | ext={extractor} gru={recurrent_gru} fs={frame_stack} "
        f"hl_gauss={num_bins} unimix={unimix} spo_eps={spo_eps} d4={d4_aug} exit_sil={exit_sil} "
        f"n_envs={n_envs} on {dev} for {aligned_total:,} steps -> {directory}"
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
    net = SOTASPONetwork(
        obs_space,
        extractor=extractor,
        features_dim=features_dim,
        num_bins=num_bins,
        recurrent_gru=recurrent_gru,
        unimix=unimix,
    ).to(dev)
    ema_net = copy.deepcopy(net).to(dev)
    ema_net.eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  Policy parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay, eps=1e-5)
    ret_scaler = PercentileScaler()

    ckpt_meta = {
        "algorithm": "sota_spo",
        "extractor": extractor,
        "features_dim": features_dim,
        "num_bins": num_bins,
        "frame_stack": frame_stack,
        "recurrent_gru": recurrent_gru,
        "unimix": unimix,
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
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gamma": gamma,
            "spo_eps": spo_eps,
            "ent_coef": ent_coef,
            "bebold": bebold,
            "d4_aug": d4_aug,
            "zpd_fullreach": zpd_fullreach,
            "exit_sil": exit_sil,
            "max_train_per_level": max_train_per_level,
        },
        "frame_stack": frame_stack,
        "action_mask": True,
        "enemy_aware_shoot": enemy_aware_shoot,
        "recurrent": recurrent_gru,
        "parameters": n_params,
        "total_timesteps": aligned_total,
        "status": "running",
        "evaluations": [],
    }
    write_report(directory, report)

    # Initial reset
    cur_obs = []
    cur_masks = []
    for i, env in enumerate(envs):
        o, _ = env.reset(seed=seed + i * 1000)
        cur_obs.append(o)
        cur_masks.append(env.action_masks())
    cur_hidden = net.init_hidden(n_envs, dev)
    prev_dones = np.zeros(n_envs, dtype=np.float32)

    # Rollout buffers
    vis_shape = obs_space["visual"].shape
    vec_shape = obs_space["vector"].shape
    buf_vis = np.zeros((n_steps, n_envs, *vis_shape), dtype=np.float32)
    buf_vec = np.zeros((n_steps, n_envs, *vec_shape), dtype=np.float32)
    buf_masks = np.zeros((n_steps, n_envs, 10), dtype=bool)
    buf_acts = np.zeros((n_steps, n_envs), dtype=np.int64)
    buf_logp = np.zeros((n_steps, n_envs), dtype=np.float32)
    buf_rews = np.zeros((n_steps, n_envs), dtype=np.float32)
    buf_vals = np.zeros((n_steps, n_envs), dtype=np.float32)
    buf_dones = np.zeros((n_steps, n_envs), dtype=np.float32)  # episode start before step t
    buf_term = np.zeros((n_steps, n_envs), dtype=np.float32)  # terminal after step t
    chunk_len = 32
    n_chunks_per_env = max(1, n_steps // chunk_len)
    if recurrent_gru:
        buf_h_pi = np.zeros((n_chunks_per_env, n_envs, features_dim), dtype=np.float32)
        buf_h_vf = np.zeros((n_chunks_per_env, n_envs, features_dim), dtype=np.float32)

    # Pure-RL per-scenario shortest-win archive (100% agent-discovered, ZERO demos!)
    ep_traj = [[] for _ in range(n_envs)]
    best_wins = {}  # sid -> (steps, neg_raw, lvl, list[(vis_f16, vec_f32, act, mask, raw_g)])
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
        # Evaluate live policy and EMA policy; keep the stronger one for this eval snapshot
        live_adapter = SOTASPOAdapter(net, device=str(dev), unimix=0.0)
        val_live = benchmark_dataset(
            live_adapter,
            dataset=ds,
            split="validation",
            frame_stack=frame_stack,
            action_mask=True,
            enemy_aware_shoot=enemy_aware_shoot,
            recurrent=recurrent_gru,
        )
        ov_l = val_live["overall"]
        sc_l = (ov_l["win_rate"], ov_l["mean_spl"] or 0.0, ov_l["mean_return_raw"])

        chosen_net, val_eval, ov, score, tag = net, val_live, ov_l, sc_l, "live"
        if eval_idx >= 2:
            ema_adapter = SOTASPOAdapter(ema_net, device=str(dev), unimix=0.0)
            val_ema = benchmark_dataset(
                ema_adapter,
                dataset=ds,
                split="validation",
                frame_stack=frame_stack,
                action_mask=True,
                enemy_aware_shoot=enemy_aware_shoot,
                recurrent=recurrent_gru,
            )
            ov_e = val_ema["overall"]
            sc_e = (ov_e["win_rate"], ov_e["mean_spl"] or 0.0, ov_e["mean_return_raw"])
            if sc_e > sc_l:
                chosen_net, val_eval, ov, score, tag = ema_net, val_ema, ov_e, sc_e, "ema"

        lvl_wrs = {int(k): v["win_rate"] for k, v in val_eval["per_level"].items()}
        sampler.update_validation(lvl_wrs, cur_steps / aligned_total)

        ckpt_dir = directory / f"eval_{eval_idx}"
        ckpt_dir.mkdir(exist_ok=True)
        ckpt_file = ckpt_dir / "model.pt"
        save_sota_spo_checkpoint(ckpt_file, chosen_net, ckpt_meta)
        last_ckpt_path = ckpt_file
        if best_score is None or score >= best_score:
            best_score = score
            best_ckpt_path = ckpt_file

        snap = {
            "checkpoint": ckpt_dir.name,
            "weights": tag,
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
            f"  step={cur_steps:>8,d} ({tag}) | val_win={ov['win_rate']:.1%} "
            f"SPL={ov['mean_spl']:.3f} ret={ov['mean_return_raw']:+.2f} | {lvl_str}"
        )

    try:
        with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            for it in range(1, n_iters + 1):
                # True global Cosine LR decay across the entire run
                progress = (it - 1) / max(1, n_iters)
                cos_mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
                cur_lr = learning_rate * cos_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                net.eval()
                for t in range(n_steps):
                    if recurrent_gru and t % chunk_len == 0:
                        c_idx = t // chunk_len
                        if c_idx < n_chunks_per_env:
                            buf_h_pi[c_idx] = cur_hidden[0].squeeze(0).detach().cpu().numpy()
                            buf_h_vf[c_idx] = cur_hidden[1].squeeze(0).detach().cpu().numpy()

                    vis_b = np.stack([o["visual"] for o in cur_obs])
                    vec_b = np.stack([o["vector"] for o in cur_obs])
                    mask_b = np.stack(cur_masks)
                    buf_vis[t] = vis_b
                    buf_vec[t] = vec_b
                    buf_masks[t] = mask_b
                    buf_dones[t] = prev_dones

                    with torch.no_grad():
                        obs_t = {
                            "visual": torch.from_numpy(vis_b).to(dev),
                            "vector": torch.from_numpy(vec_b).to(dev),
                        }
                        if recurrent_gru:
                            keep = torch.from_numpy(1.0 - prev_dones).to(dev).view(1, n_envs, 1)
                            cur_hidden = (cur_hidden[0] * keep, cur_hidden[1] * keep)
                        logits, vf_logits, cur_hidden = net.forward_step(obs_t, cur_hidden)
                        masks_t = torch.from_numpy(mask_b).to(dev)
                        probs = masked_unimix_probs(logits, masks_t, unimix=unimix)
                        dist = torch.distributions.Categorical(probs=probs)
                        acts_t = dist.sample()
                        logp_t = torch.log(probs.gather(1, acts_t.unsqueeze(1)).squeeze(1).clamp(min=1e-8))
                        vals_t = net.hl_gauss.expected_value(vf_logits)

                    acts_np = acts_t.cpu().numpy()
                    buf_acts[t] = acts_np
                    buf_logp[t] = logp_t.cpu().numpy()
                    buf_vals[t] = vals_t.cpu().numpy()

                    next_dones = np.zeros(n_envs, dtype=np.float32)
                    for i, env in enumerate(envs):
                        a_i = int(acts_np[i])
                        o_next, r_i, term, trunc, info = env.step(a_i)
                        done = bool(term or trunc)
                        buf_rews[t, i] = float(r_i)
                        buf_term[t, i] = 1.0 if done else 0.0
                        next_dones[i] = 1.0 if done else 0.0
                        if exit_sil:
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

                            if exit_sil and info.get("win") and ep_traj[i]:
                                sid = info.get("scenario_id") or "L01_S0000"
                                lvl = int(sid.split("_")[0][1:]) if sid.startswith("L") else 1
                                g_ret = 0.0
                                ep_items = []
                                for v_im, v_vc, ac, mk, rw in reversed(ep_traj[i]):
                                    g_ret = rw + gamma * g_ret
                                    ep_items.append((v_im, v_vc, ac, mk, float(g_ret)))
                                ep_items.reverse()
                                rank = (int(info.get("steps", len(ep_items))), -float(info.get("total_reward", 0.0)))
                                prev_best = best_wins.get(sid)
                                if prev_best is None:
                                    best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                                    best_wins_by_level[lvl].append(sid)
                                elif rank <= (prev_best[0], prev_best[1]):
                                    best_wins[sid] = (rank[0], rank[1], lvl, ep_items)
                            ep_traj[i].clear()
                            o_next, _ = env.reset()
                        cur_obs[i] = o_next
                        cur_masks[i] = env.action_masks()
                    prev_dones = next_dones
                    global_step += n_envs

                # Bootstrap final value for GAE
                with torch.no_grad():
                    obs_last = {
                        "visual": torch.from_numpy(np.stack([o["visual"] for o in cur_obs])).to(dev),
                        "vector": torch.from_numpy(np.stack([o["vector"] for o in cur_obs])).to(dev),
                    }
                    h_last = cur_hidden
                    if recurrent_gru:
                        keep = torch.from_numpy(1.0 - prev_dones).to(dev).view(1, n_envs, 1)
                        h_last = (h_last[0] * keep, h_last[1] * keep)
                    _, vf_last_logits, _ = net.forward_step(obs_last, h_last)
                    last_vals = net.hl_gauss.expected_value(vf_last_logits).cpu().numpy()

                # GAE calculation in exact original reward units
                adv = np.zeros((n_steps, n_envs), dtype=np.float32)
                last_gae = np.zeros(n_envs, dtype=np.float32)
                for t in reversed(range(n_steps)):
                    non_term = 1.0 - buf_term[t]
                    next_v = last_vals if t == n_steps - 1 else buf_vals[t + 1]
                    delta = buf_rews[t] + gamma * next_v * non_term - buf_vals[t]
                    last_gae = delta + gamma * gae_lambda * non_term * last_gae
                    adv[t] = last_gae
                returns = adv + buf_vals
                scale = ret_scaler.update(returns)
                norm_adv = (adv - adv.mean()) / max(1e-6, adv.std() + 1e-8)

                # SPO + HL-Gauss Update
                net.train()
                if recurrent_gru and n_steps >= chunk_len:
                    usable_t = n_chunks_per_env * chunk_len
                    # Shape: (n_chunks_per_env * n_envs, chunk_len, ...)
                    c_vis = buf_vis[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs, *vis_shape).transpose(0, 2, 1, 3, 4, 5).reshape(-1, chunk_len, *vis_shape)
                    c_vec = buf_vec[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs, *vec_shape).transpose(0, 2, 1, 3).reshape(-1, chunk_len, *vec_shape)
                    c_masks = buf_masks[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs, 10).transpose(0, 2, 1, 3).reshape(-1, chunk_len, 10)
                    c_acts = buf_acts[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs).transpose(0, 2, 1).reshape(-1, chunk_len)
                    c_logp = buf_logp[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs).transpose(0, 2, 1).reshape(-1, chunk_len)
                    c_adv = norm_adv[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs).transpose(0, 2, 1).reshape(-1, chunk_len)
                    c_ret = returns[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs).transpose(0, 2, 1).reshape(-1, chunk_len)
                    c_done = buf_dones[:usable_t].reshape(n_chunks_per_env, chunk_len, n_envs).transpose(0, 2, 1).reshape(-1, chunk_len)
                    c_hpi = buf_h_pi.reshape(-1, features_dim)
                    c_hvf = buf_h_vf.reshape(-1, features_dim)

                    total_chunks = c_vis.shape[0]
                    mb_chunks = max(1, batch_size // chunk_len)
                    for _ in range(n_epochs):
                        perm = np.random.permutation(total_chunks)
                        for start in range(0, total_chunks, mb_chunks):
                            idx = perm[start : start + mb_chunks]
                            v_t = torch.from_numpy(c_vis[idx]).to(dev)
                            vc_t = torch.from_numpy(c_vec[idx]).to(dev)
                            m_t = torch.from_numpy(c_masks[idx]).to(dev)
                            a_t = torch.from_numpy(c_acts[idx]).to(dev)
                            olp_t = torch.from_numpy(c_logp[idx]).to(dev)
                            ad_t = torch.from_numpy(c_adv[idx]).to(dev)
                            rt_t = torch.from_numpy(c_ret[idx]).to(dev)
                            dn_t = torch.from_numpy(c_done[idx]).to(dev)
                            h0 = (
                                torch.from_numpy(c_hpi[idx]).unsqueeze(0).to(dev),
                                torch.from_numpy(c_hvf[idx]).unsqueeze(0).to(dev),
                            )
                            logits, vf_logits = net.forward_sequence(v_t, vc_t, dn_t, h0)
                            probs = masked_unimix_probs(logits, m_t, unimix=unimix)
                            new_logp = torch.log(probs.gather(-1, a_t.unsqueeze(-1)).squeeze(-1).clamp(min=1e-8))
                            entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1).mean()
                            ratio = torch.exp((new_logp - olp_t).clamp(-10.0, 10.0))
                            # ICML 2025 Simple Policy Optimization (SPO) smooth TV-penalized surrogate
                            spo_obj = ratio * ad_t - (torch.abs(ad_t) / (2.0 * spo_eps)) * ((ratio - 1.0) ** 2)
                            pg_loss = -spo_obj.mean()
                            vf_loss = net.hl_gauss.loss(vf_logits.reshape(-1, num_bins), rt_t.reshape(-1))
                            loss = pg_loss + vf_coef * vf_loss - ent_coef * entropy
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                            optimizer.step()
                            net.project_weights_()
                else:
                    flat_n = n_steps * n_envs
                    f_vis = buf_vis.reshape(flat_n, *vis_shape)
                    f_vec = buf_vec.reshape(flat_n, *vec_shape)
                    f_masks = buf_masks.reshape(flat_n, 10)
                    f_acts = buf_acts.reshape(flat_n)
                    f_logp = buf_logp.reshape(flat_n)
                    f_adv = norm_adv.reshape(flat_n)
                    f_ret = returns.reshape(flat_n)
                    for _ in range(n_epochs):
                        perm = np.random.permutation(flat_n)
                        for start in range(0, flat_n, batch_size):
                            idx = perm[start : start + batch_size]
                            obs_mb = {
                                "visual": torch.from_numpy(f_vis[idx]).to(dev),
                                "vector": torch.from_numpy(f_vec[idx]).to(dev),
                            }
                            m_t = torch.from_numpy(f_masks[idx]).to(dev)
                            a_t = torch.from_numpy(f_acts[idx]).to(dev)
                            olp_t = torch.from_numpy(f_logp[idx]).to(dev)
                            ad_t = torch.from_numpy(f_adv[idx]).to(dev)
                            rt_t = torch.from_numpy(f_ret[idx]).to(dev)

                            logits, vf_logits, _ = net.forward_step(obs_mb)
                            probs = masked_unimix_probs(logits, m_t, unimix=unimix)
                            new_logp = torch.log(probs.gather(1, a_t.unsqueeze(1)).squeeze(1).clamp(min=1e-8))
                            entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1).mean()
                            ratio = torch.exp((new_logp - olp_t).clamp(-10.0, 10.0))
                            spo_obj = ratio * ad_t - (torch.abs(ad_t) / (2.0 * spo_eps)) * ((ratio - 1.0) ** 2)
                            pg_loss = -spo_obj.mean()
                            vf_loss = net.hl_gauss.loss(vf_logits, rt_t)
                            loss = pg_loss + vf_coef * vf_loss - ent_coef * entropy
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                            optimizer.step()
                            net.project_weights_()

                # D4 8x Symmetrized ExIt-SIL Self-Distillation (100% Pure RL!)
                if exit_sil:
                    active_lvls = [l for l, sids in best_wins_by_level.items() if sids]
                    total_items = sum(len(best_wins[s][3]) for l in active_lvls for s in best_wins_by_level[l])
                    if active_lvls and total_items >= batch_size:
                        lvl_w = np.array([float(l) ** 2.2 for l in active_lvls], dtype=np.float64)
                        lvl_w /= lvl_w.sum()
                        if recurrent_gru:
                            for _ in range(max(4, sil_updates // 2)):
                                chosen_lvls = sil_rng.choice(active_lvls, size=8, p=lvl_w, replace=True)
                                seq_losses = []
                                for lv in chosen_lvls:
                                    sids = best_wins_by_level[int(lv)]
                                    sid = sids[int(sil_rng.randint(len(sids)))]
                                    traj = best_wins[sid][3][:96]
                                    v_s = torch.from_numpy(np.stack([x[0] for x in traj]).astype(np.float32)).to(dev)
                                    vc_s = torch.from_numpy(np.stack([x[1] for x in traj])).to(dev)
                                    a_s = torch.from_numpy(np.array([x[2] for x in traj], dtype=np.int64)).to(dev)
                                    m_s = torch.from_numpy(np.stack([x[3] for x in traj])).to(dev)
                                    r_s = torch.from_numpy(np.array([x[4] for x in traj], dtype=np.float32)).to(dev)
                                    if d4_aug:
                                        v_s, vc_s, a_s, m_s = _transform_episode_d4_torch(
                                            v_s, vc_s, a_s, m_s, int(sil_rng.randint(8))
                                        )
                                    dn_s = torch.zeros((1, len(traj)), dtype=torch.float32, device=dev)
                                    h0 = net.init_hidden(1, dev)
                                    l_seq, vf_seq = net.forward_sequence(
                                        v_s.unsqueeze(0), vc_s.unsqueeze(0), dn_s, h0
                                    )
                                    p_seq = masked_unimix_probs(l_seq.squeeze(0), m_s, unimix=unimix)
                                    lp = torch.log(p_seq.gather(1, a_s.unsqueeze(1)).squeeze(1).clamp(min=1e-8))
                                    ent = -(p_seq * torch.log(p_seq.clamp(min=1e-8))).sum(dim=-1).mean()
                                    v_l = net.hl_gauss.loss(vf_seq.squeeze(0), r_s)
                                    seq_losses.append(sil_coef * (-lp.mean() + 0.2 * v_l) - 0.01 * ent)
                                loss = torch.stack(seq_losses).mean()
                                optimizer.zero_grad()
                                loss.backward()
                                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                                optimizer.step()
                                net.project_weights_()
                        else:
                            for _ in range(sil_updates):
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
                                # Exact 8-fold D4 symmetry augmentation on EVERY self-distillation sample!
                                if d4_aug:
                                    sym_ids = torch.randint(0, 8, (batch_size,), device=dev)
                                    vis_t, vec_t, act_t, mask_t = transform_batch_d4_torch(
                                        vis_t, vec_t, act_t, mask_t, sym_ids
                                    )
                                logits, vf_logits, _ = net.forward_step({"visual": vis_t, "vector": vec_t})
                                probs = masked_unimix_probs(logits, mask_t, unimix=unimix)
                                logp = torch.log(probs.gather(1, act_t.unsqueeze(1)).squeeze(1).clamp(min=1e-8))
                                ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1).mean()
                                vf_l = net.hl_gauss.loss(vf_logits, ret_t)
                                loss = sil_coef * (-logp.mean() + 0.2 * vf_l) - 0.01 * ent
                                optimizer.zero_grad()
                                loss.backward()
                                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                                optimizer.step()
                                net.project_weights_()

                # Update Polyak EMA policy weights
                with torch.no_grad():
                    for p_ema, p_live in zip(ema_net.parameters(), net.parameters(), strict=True):
                        p_ema.data.mul_(ema_tau).add_(p_live.data, alpha=1.0 - ema_tau)

                if global_step >= next_log and recent:
                    next_log = global_step + LOG_INTERVAL
                    outcomes = Counter(r["outcome"] for r in recent)
                    raw = float(np.mean([r["episode_return_raw"] for r in recent]))
                    hi = " ".join(f"L{l}:{len(best_wins_by_level[l])}" for l in (7, 8, 9))
                    print(
                        f"  step={global_step:>8,d} lr={cur_lr:.1e} sc={scale:4.1f} raw={raw:+6.2f} "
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
    print(f"Completed SOTA SPO {prefix}. Best={report['best']} val_win={best_score[0]:.1%} SPL={best_score[1]:.3f}")
    return directory / "final.pt"


def main(argv=None):
    ap = argparse.ArgumentParser(description="2024–2025 SOTA SPO + HL-Gauss + SimBaV2 + GRU + D4-8x ExIt-SIL trainer")
    ap.add_argument("--name", required=True)
    ap.add_argument(
        "--extractor",
        choices=("coord_spatial", "relational", "simba_coord", "simbav2_coord", "drc_plan", "spectral_drc"),
        default="drc_plan",
    )
    ap.add_argument("--dataset", default="maze_v1")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=335_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--spo-eps", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--unimix", type=float, default=0.01)
    ap.add_argument("--frame-stack", type=int, default=4)
    ap.add_argument("--recurrent-gru", action="store_true")
    ap.add_argument("--no-exit-sil", action="store_true")
    ap.add_argument("--no-d4-aug", action="store_true")
    ap.add_argument("--max-train-per-level", type=int, default=None)
    args = ap.parse_args(argv)

    for seed in args.seed:
        prefix = f"{args.name}_{Path(args.dataset).name}_s{seed}"
        train_sota_spo(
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
            weight_decay=args.weight_decay,
            spo_eps=args.spo_eps,
            ent_coef=args.ent_coef,
            unimix=args.unimix,
            frame_stack=args.frame_stack,
            recurrent_gru=args.recurrent_gru,
            d4_aug=not args.no_d4_aug,
            exit_sil=not args.no_exit_sil,
            max_train_per_level=args.max_train_per_level,
        )


if __name__ == "__main__":
    main()
