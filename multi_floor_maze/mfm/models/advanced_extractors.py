"""Advanced spatial, relational, SimBa, and iterative-planning feature extractors.

Grounded in peer-reviewed gridworld & deep RL architectures:
- CoordSpatialExtractor: IMPALA ResNet (Espeholt et al., ICML 2018) + CoordConv (Liu et al., NeurIPS 2018)
- RelationalSpatialExtractor: Relational Deep RL (Zambaldi et al., ICLR 2019) + Pre-LN MHSA (Parisotto et al., ICML 2020)
- SimBaCoordExtractor: SimBa Residual-LayerNorm Scaling (Lee et al., ICLR 2025)
- DeepPlanningConvExtractor: Deep Repeated Conv Planning (Guez et al., ICML 2019; Bush et al., ICLR 2025 Oral)
"""

import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


class _ResBlock(nn.Module):
    """Lightweight IMPALA-style residual convolutional block."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class _SimBaBlock(nn.Module):
    """SimBa residual MLP block: x + Linear(ReLU(Linear(LayerNorm(x)))) (Lee et al., ICLR 2025)."""

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * hidden_mult)
        self.fc2 = nn.Linear(dim * hidden_mult, dim)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


def _make_coord_grid(h: int, w: int) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
    xs = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
    return torch.cat([xs, ys], dim=1)


class CoordSpatialExtractor(BaseFeaturesExtractor):
    """IMPALA-style ResNet + CoordConv + compact 3x3 directional + center + max pooling."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_ch, h, w = observation_space["visual"].shape
        vec_dim = observation_space["vector"].shape[0]
        self.register_buffer("coord_grid", _make_coord_grid(h, w), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(n_ch + 2, 32, kernel_size=3, padding=1),
            _ResBlock(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            _ResBlock(64),
            nn.ReLU(),
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
        )
        self.center_head = nn.Sequential(
            nn.Conv2d(64, 8, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.max_pool = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten())

        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        fusion_in = 16 * 9 + 8 * 9 + 64 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        vis_in = obs["visual"]
        batch = vis_in.shape[0]
        coords = self.coord_grid.expand(batch, -1, -1, -1).to(dtype=vis_in.dtype)
        feat = self.stem(torch.cat([vis_in, coords], dim=1))
        h, w = feat.shape[-2], feat.shape[-1]
        cy, cx = h // 2, w // 2
        center = feat[:, :, max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2]
        combined = torch.cat(
            [
                self.spatial_head(feat),
                self.center_head(center),
                self.max_pool(feat),
                self.vec_net(obs["vector"]),
            ],
            dim=1,
        )
        return self.fusion(combined)


class RelationalSpatialExtractor(BaseFeaturesExtractor):
    """Relational Deep RL (Zambaldi et al., ICLR 2019) with Pre-LN Multi-Head Self-Attention.

    Turns every spatial cell of the 9x9 egocentric grid into a token (with CoordConv
    positional encoding) plus a state-vector CLS token, enabling direct pairwise
    attention between keys, locked doors, stairs, enemies, and the agent's inventory.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128, d_model: int = 64):
        super().__init__(observation_space, features_dim)
        n_ch, h, w = observation_space["visual"].shape
        vec_dim = observation_space["vector"].shape[0]
        self.d_model = d_model
        self.register_buffer("coord_grid", _make_coord_grid(h, w), persistent=False)

        self.conv = nn.Sequential(
            nn.Conv2d(n_ch + 2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.vec_token = nn.Sequential(
            nn.Linear(vec_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.center_head = nn.Sequential(
            nn.Conv2d(d_model, 8, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        fusion_in = d_model * 3 + 8 * 9
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        vis_in = obs["visual"]
        batch, _, h, w = vis_in.shape
        coords = self.coord_grid.expand(batch, -1, -1, -1).to(dtype=vis_in.dtype)
        grid_feat = self.conv(torch.cat([vis_in, coords], dim=1))  # (B, D, H, W)
        spatial_tokens = grid_feat.flatten(2).transpose(1, 2)  # (B, H*W, D)
        cls_token = self.vec_token(obs["vector"]).unsqueeze(1)  # (B, 1, D)
        tokens = torch.cat([cls_token, spatial_tokens], dim=1)  # (B, 1+H*W, D)
        attended = self.transformer(tokens)

        cls_out = attended[:, 0, :]
        sp_out = attended[:, 1:, :]
        sp_max = sp_out.max(dim=1).values
        sp_mean = sp_out.mean(dim=1)
        sp_grid = sp_out.transpose(1, 2).view(batch, self.d_model, h, w)
        cy, cx = h // 2, w // 2
        center = self.center_head(sp_grid[:, :, max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2])
        return self.fusion(torch.cat([cls_out, sp_max, sp_mean, center], dim=1))


class SimBaCoordExtractor(BaseFeaturesExtractor):
    """SimBa simplicity-bias residual-LayerNorm architecture (Lee et al., ICLR 2025) + CoordSpatial."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        self.base = CoordSpatialExtractor(observation_space, features_dim=256)
        self.simba = nn.Sequential(
            _SimBaBlock(256, hidden_mult=2),
            _SimBaBlock(256, hidden_mult=2),
            nn.LayerNorm(256),
            nn.Linear(256, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        return self.simba(self.base(obs))


class DeepPlanningConvExtractor(BaseFeaturesExtractor):
    """Weight-tied Iterative Planning ConvNet (Guez et al. 2019; Bush et al. ICLR 2025 Oral).

    Applies a shared residual spatial propagation block for T=5 ticks with input
    injection, expanding the effective receptive field across the entire 9x9 grid
    so wall routing, key-door paths, and enemy threats propagate globally with
    parameter sharing that improves OOD topology generalization.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128, n_ticks: int = 5):
        super().__init__(observation_space, features_dim)
        n_ch, h, w = observation_space["visual"].shape
        vec_dim = observation_space["vector"].shape[0]
        self.n_ticks = int(n_ticks)
        self.register_buffer("coord_grid", _make_coord_grid(h, w), persistent=False)

        self.in_proj = nn.Sequential(
            nn.Conv2d(n_ch + 2, 48, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Weight-tied planning cell taking [hidden_state, input_encoding] -> delta
        self.plan_cell = nn.Sequential(
            nn.Conv2d(96, 48, kernel_size=3, padding=1),
            nn.GroupNorm(4, 48),
            nn.ReLU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
        )
        self.gate = nn.Conv2d(96, 48, kernel_size=1)

        self.spatial_head = nn.Sequential(
            nn.Conv2d(48, 16, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
        )
        self.center_head = nn.Sequential(
            nn.Conv2d(48, 12, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.max_pool = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten())
        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            _SimBaBlock(64, hidden_mult=2),
            nn.LayerNorm(64),
        )
        fusion_in = 16 * 9 + 12 * 9 + 48 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        vis_in = obs["visual"]
        batch, _, h, w = vis_in.shape
        coords = self.coord_grid.expand(batch, -1, -1, -1).to(dtype=vis_in.dtype)
        x0 = self.in_proj(torch.cat([vis_in, coords], dim=1))
        state = x0
        for _ in range(self.n_ticks):
            inp = torch.cat([state, x0], dim=1)
            upd = self.plan_cell(inp)
            g = torch.sigmoid(self.gate(inp))
            state = state + g * upd
        state = torch.relu(state)
        cy, cx = h // 2, w // 2
        center = state[:, :, max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2]
        combined = torch.cat(
            [
                self.spatial_head(state),
                self.center_head(center),
                self.max_pool(state),
                self.vec_net(obs["vector"]),
            ],
            dim=1,
        )
        return self.fusion(combined)


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=eps)


class _SimBaV2Block(nn.Module):
    """SimBaV2 hyperspherical residual LERP block (Lee et al., ICML 2025 Spotlight).

    Projects hidden features and intermediate updates onto the unit L2 hypersphere
    and combines them via a learnable spherical linear interpolation (LERP), preventing
    unbounded feature/weight growth and plasticity loss over long RL horizons.
    """

    def __init__(self, dim: int, hidden_mult: int = 2, init_alpha: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * hidden_mult, bias=False)
        self.fc2 = nn.Linear(dim * hidden_mult, dim, bias=False)
        self.scale = nn.Parameter(torch.ones(dim * hidden_mult))
        logit = float(torch.logit(torch.tensor(init_alpha)).item())
        self.lerp_logit = nn.Parameter(torch.full((dim,), logit))
        self.project_weights_()

    @torch.no_grad()
    def project_weights_(self):
        self.fc1.weight.data = _l2_norm(self.fc1.weight.data)
        self.fc2.weight.data = _l2_norm(self.fc2.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x) * self.scale)
        h = _l2_norm(self.fc2(h))
        alpha = torch.sigmoid(self.lerp_logit)
        return _l2_norm((1.0 - alpha) * x + alpha * h)


class SimBaV2CoordExtractor(BaseFeaturesExtractor):
    """SimBaV2 hyperspherical normalization extractor (Lee et al., ICML 2025 Spotlight).

    Uses CoordSpatial visual encoding followed by unit-hypersphere embedding and
    stacked SimBaV2 hyperspherical residual LERP blocks. Call ``project_weights_()``
    after each optimizer step to keep weight rows on the unit hypersphere.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128, width: int = 256):
        super().__init__(observation_space, features_dim)
        self.base = CoordSpatialExtractor(observation_space, features_dim=width)
        self.embed = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList(
            [_SimBaV2Block(width, hidden_mult=2) for _ in range(3)]
        )
        self.out_proj = nn.Linear(width, features_dim, bias=False)
        self.out_scale = nn.Parameter(torch.full((features_dim,), 2.0))
        self.project_weights_()

    @torch.no_grad()
    def project_weights_(self):
        self.embed.weight.data = _l2_norm(self.embed.weight.data)
        self.out_proj.weight.data = _l2_norm(self.out_proj.weight.data)
        for blk in self.blocks:
            blk.project_weights_()

    def forward(self, obs):
        h = _l2_norm(self.embed(self.base(obs)))
        for blk in self.blocks:
            h = blk(h)
        return _l2_norm(self.out_proj(h)) * self.out_scale


class SpectralDRCExtractor(BaseFeaturesExtractor):
    """DRC Planning (T=5) with Spectral Norm + LayerNorm (BTR ICML 2025 / PQN ICLR 2025)."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128, n_ticks: int = 5):
        super().__init__(observation_space, features_dim)
        n_ch, h, w = observation_space["visual"].shape
        vec_dim = observation_space["vector"].shape[0]
        self.n_ticks = int(n_ticks)
        self.register_buffer("coord_grid", _make_coord_grid(h, w), persistent=False)

        self.in_proj = nn.Sequential(
            spectral_norm(nn.Conv2d(n_ch + 2, 48, kernel_size=3, padding=1)),
            nn.ReLU(),
        )
        self.plan_cell = nn.Sequential(
            spectral_norm(nn.Conv2d(96, 48, kernel_size=3, padding=1)),
            nn.GroupNorm(4, 48),
            nn.ReLU(),
            spectral_norm(nn.Conv2d(48, 48, kernel_size=3, padding=1)),
        )
        self.gate = spectral_norm(nn.Conv2d(96, 48, kernel_size=1))
        self.spatial_head = nn.Sequential(
            spectral_norm(nn.Conv2d(48, 16, kernel_size=1)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
        )
        self.center_head = nn.Sequential(
            spectral_norm(nn.Conv2d(48, 12, kernel_size=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.max_pool = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten())
        self.vec_net = nn.Sequential(
            spectral_norm(nn.Linear(vec_dim, 64)),
            nn.LayerNorm(64),
            nn.ReLU(),
            spectral_norm(nn.Linear(64, 64)),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        fusion_in = 16 * 9 + 12 * 9 + 48 + 64
        self.fusion = nn.Sequential(
            spectral_norm(nn.Linear(fusion_in, features_dim)),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        vis_in = obs["visual"]
        batch, _, h, w = vis_in.shape
        coords = self.coord_grid.expand(batch, -1, -1, -1).to(dtype=vis_in.dtype)
        x0 = self.in_proj(torch.cat([vis_in, coords], dim=1))
        state = x0
        for _ in range(self.n_ticks):
            inp = torch.cat([state, x0], dim=1)
            upd = self.plan_cell(inp)
            g = torch.sigmoid(self.gate(inp))
            state = state + g * upd
        state = torch.relu(state)
        cy, cx = h // 2, w // 2
        center = state[:, :, max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2]
        combined = torch.cat(
            [
                self.spatial_head(state),
                self.center_head(center),
                self.max_pool(state),
                self.vec_net(obs["vector"]),
            ],
            dim=1,
        )
        return self.fusion(combined)
