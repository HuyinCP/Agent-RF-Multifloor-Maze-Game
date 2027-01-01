"""Locally observable Gymnasium wrappers for action masking, D4 symmetry, frame stacking & exploration."""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mfm.env.tiles import DIR_DELTA, Tile


def compute_action_mask(env, *, enemy_aware_shoot: bool = False) -> np.ndarray:
    """Return a boolean mask of valid actions using strictly local observable state.

    Every check depends only on the agent's immediate 1-tile neighborhood (visible
    inside the 9x9 egocentric window) and own inventory/resources (keys, ammo,
    stamina, last_dir, floor). When ``enemy_aware_shoot=True``, shooting is only
    enabled when a living enemy exists on the current floor (already exposed in
    ``obs['vector'][14]`` as ``enemy_prox > -1.0``).
    """
    base = env.unwrapped
    mask = np.zeros(10, dtype=bool)
    grid = base.floors[base.agent.floor]
    h, w = grid.shape
    ax, ay, af = base.agent.x, base.agent.y, base.agent.floor

    def can_enter(nx, ny):
        if not (0 <= nx < w and 0 <= ny < h):
            return False
        t = int(grid[ny, nx])
        if t == int(Tile.WALL):
            return False
        if t == int(Tile.DOOR) and base.agent.keys <= 0:
            return False
        return True

    for a in range(4):
        dx, dy = DIR_DELTA[a]
        if can_enter(ax + dx, ay + dy):
            mask[a] = True

    has_enemy_on_floor = (
        any(e.alive and e.floor == af for e in base.enemies) if enemy_aware_shoot else True
    )
    if base.agent.ammo > 0 and has_enemy_on_floor:
        for a in range(4, 8):
            dx, dy = DIR_DELTA[a - 4]
            nx, ny = ax + dx, ay + dy
            if 0 <= nx < w and 0 <= ny < h and int(grid[ny, nx]) not in (
                int(Tile.WALL),
                int(Tile.DOOR),
            ):
                mask[a] = True

    if base.agent.stamina > 0:
        dx, dy = base.agent.last_dir
        if can_enter(ax + dx, ay + dy):
            mask[8] = True

    cur = int(grid[ay, ax])
    if (cur == int(Tile.STAIR_UP) and af < base.nf - 1) or (
        cur == int(Tile.STAIR_DOWN) and af > 0
    ):
        mask[9] = True

    if not mask.any():
        mask[0] = True
    return mask


def _delegate_action_mask(env, *, enemy_aware_shoot: bool = False) -> np.ndarray:
    if hasattr(env, "action_masks"):
        return env.action_masks()
    return compute_action_mask(env, enemy_aware_shoot=enemy_aware_shoot)


class ActionMaskWrapper(gym.Wrapper):
    """Expose ``action_masks()`` for sb3_contrib.MaskablePPO (Huang & Ontanon 2022)."""

    def __init__(self, env: gym.Env, *, enemy_aware_shoot: bool = False):
        super().__init__(env)
        self.enemy_aware_shoot = bool(enemy_aware_shoot)

    def action_masks(self) -> np.ndarray:
        return _delegate_action_mask(self.env, enemy_aware_shoot=self.enemy_aware_shoot)


class FrameStackDictWrapper(gym.Wrapper):
    """Stack the last ``n_stack`` Dict observations along channel/feature axes."""

    def __init__(self, env: gym.Env, n_stack: int = 4):
        super().__init__(env)
        if n_stack < 1:
            raise ValueError("n_stack must be >= 1")
        self.n_stack = int(n_stack)
        vis_sp = env.observation_space["visual"]
        vec_sp = env.observation_space["vector"]
        c, h, w = vis_sp.shape
        self.observation_space = spaces.Dict(
            {
                "visual": spaces.Box(
                    low=float(vis_sp.low.min()),
                    high=float(vis_sp.high.max()),
                    shape=(c * self.n_stack, h, w),
                    dtype=vis_sp.dtype,
                ),
                "vector": spaces.Box(
                    low=float(vec_sp.low.min()),
                    high=float(vec_sp.high.max()),
                    shape=(vec_sp.shape[0] * self.n_stack,),
                    dtype=vec_sp.dtype,
                ),
            }
        )
        self._vis_frames = deque(maxlen=self.n_stack)
        self._vec_frames = deque(maxlen=self.n_stack)

    def _stacked(self):
        return {
            "visual": np.concatenate(list(self._vis_frames), axis=0),
            "vector": np.concatenate(list(self._vec_frames), axis=0),
        }

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._vis_frames.clear()
        self._vec_frames.clear()
        for _ in range(self.n_stack):
            self._vis_frames.append(obs["visual"])
            self._vec_frames.append(obs["vector"])
        return self._stacked(), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self._vis_frames.append(obs["visual"])
        self._vec_frames.append(obs["vector"])
        return self._stacked(), reward, term, trunc, info

    def action_masks(self) -> np.ndarray:
        return _delegate_action_mask(self.env)


class InventoryExplorationWrapper(gym.Wrapper):
    """Training-only bonus for revisiting tiles after key/door inventory state changes."""

    def __init__(self, env: gym.Env, bonus: float = 0.04, max_bonus_per_episode: float = 2.0):
        super().__init__(env)
        self.bonus = float(bonus)
        self.max_bonus_per_episode = float(max_bonus_per_episode)
        self._seen = set()
        self._earned = 0.0

    def _key(self):
        base = self.env.unwrapped
        return (
            base.agent.x,
            base.agent.y,
            base.agent.floor,
            base.keys_collected,
            base.doors_opened,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._seen = {self._key()}
        self._earned = 0.0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        base = self.env.unwrapped
        state = self._key()
        extra = 0.0
        if (
            (base.keys_collected > 0 or base.doors_opened > 0)
            and state not in self._seen
            and self._earned < self.max_bonus_per_episode
        ):
            self._seen.add(state)
            extra = min(self.bonus, self.max_bonus_per_episode - self._earned)
            self._earned += extra
        return obs, float(reward) + extra, term, trunc, info

    def action_masks(self) -> np.ndarray:
        return _delegate_action_mask(self.env)


class BeBoldExplorationWrapper(gym.Wrapper):
    """BeBold boundary exploration (Zhang et al., ICLR 2021) conditioned on inventory state.

    Rewards crossing from more-visited to less-visited states within an episode:
      r_int(s, s') = scale * max(1/sqrt(N(s')) - 1/sqrt(N(s)), 0)
    where state includes (x, y, floor, keys_collected, doors_opened) so picking up a
    key turns already-visited rooms back into an informative frontier toward the door,
    while oscillating between two visited tiles yields 0 intrinsic bonus.
    """

    def __init__(self, env: gym.Env, scale: float = 0.08, max_bonus_per_episode: float = 3.0):
        super().__init__(env)
        self.scale = float(scale)
        self.max_bonus_per_episode = float(max_bonus_per_episode)
        self._counts: dict = {}
        self._prev_state = None
        self._earned = 0.0

    def _state_key(self):
        base = self.env.unwrapped
        return (
            base.agent.x,
            base.agent.y,
            base.agent.floor,
            base.keys_collected,
            base.doors_opened,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        s = self._state_key()
        self._counts = {s: 1}
        self._prev_state = s
        self._earned = 0.0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        s_next = self._state_key()
        n_prev = self._counts.get(self._prev_state, 1)
        n_next = self._counts.get(s_next, 0) + 1
        self._counts[s_next] = n_next
        diff = (1.0 / np.sqrt(n_next)) - (1.0 / np.sqrt(n_prev))
        extra = 0.0
        if diff > 0.0 and self._earned < self.max_bonus_per_episode:
            extra = min(self.scale * float(diff), self.max_bonus_per_episode - self._earned)
            self._earned += extra
        self._prev_state = s_next
        return obs, float(reward) + extra, term, trunc, info

    def action_masks(self) -> np.ndarray:
        return _delegate_action_mask(self.env)


def _transform_vec2(dx: float, dy: float, k: int, flip: bool) -> tuple[float, float]:
    """Match np.rot90(grid, k, axes=(1, 2)) followed by optional horizontal flip."""
    x, y = float(dx), float(dy)
    for _ in range(k % 4):
        x, y = y, -x
    if flip:
        x = -x
    return x, y


def _build_d4_tables():
    delta_to_dir = {(0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3}
    tables = []
    for k in range(4):
        for flip in (False, True):
            env_to_aug = list(range(10))
            for a_env in range(4):
                dx, dy = DIR_DELTA[a_env]
                nx, ny = _transform_vec2(dx, dy, k, flip)
                a_aug = delta_to_dir[(int(round(nx)), int(round(ny)))]
                env_to_aug[a_env] = a_aug
                env_to_aug[a_env + 4] = a_aug + 4
            aug_to_env = [0] * 10
            for a_env, a_aug in enumerate(env_to_aug):
                aug_to_env[a_aug] = a_env
            tables.append((k, flip, env_to_aug, aug_to_env))
    return tables


D4_SYMMETRIES = _build_d4_tables()


def transform_obs_d4(obs: dict, sym_idx: int) -> dict:
    """Apply D4 symmetry ``sym_idx`` (0..7) to single-frame or frame-stacked Dict obs."""
    k, flip, _, _ = D4_SYMMETRIES[int(sym_idx) % 8]
    vis = np.rot90(obs["visual"], k=k, axes=(1, 2))
    if flip:
        vis = np.flip(vis, axis=2)
    vis = np.ascontiguousarray(vis)

    vec = obs["vector"].copy()
    n_frames = vec.shape[0] // 15
    for f in range(n_frames):
        off = f * 15
        gx, gy = _transform_vec2(vec[off + 6], vec[off + 7], k, flip)
        vec[off + 6], vec[off + 7] = gx, gy
        lx, ly = _transform_vec2(vec[off + 9], vec[off + 10], k, flip)
        vec[off + 9], vec[off + 10] = lx, ly
    return {"visual": vis, "vector": vec}


def transform_mask_d4(mask: np.ndarray, sym_idx: int) -> np.ndarray:
    """Permute a 10-action boolean mask into symmetry frame ``sym_idx``."""
    _, _, env_to_aug, _ = D4_SYMMETRIES[int(sym_idx) % 8]
    out = np.zeros(10, dtype=bool)
    for a_env, a_aug in enumerate(env_to_aug):
        out[a_aug] = bool(mask[a_env])
    return out


def transform_batch_d4_torch(vis, vec, acts, masks, sym_ids):
    """Vectorized exact D4 batch augmentation on CPU/GPU tensors.

    vis: (B, C, H, W), vec: (B, 15*F), acts: (B,), masks: (B, 10), sym_ids: (B,) in 0..7.
    """
    import torch

    out_vis = vis.clone()
    out_vec = vec.clone()
    out_acts = acts.clone()
    out_masks = masks.clone()
    n_frames = vec.shape[1] // 15
    device = vis.device

    for s in range(1, 8):
        idx = (sym_ids == s).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        k, flip, env_to_aug, _ = D4_SYMMETRIES[s]
        v = torch.rot90(vis[idx], k=k, dims=(2, 3))
        if flip:
            v = torch.flip(v, dims=(3,))
        out_vis[idx] = v

        vv = vec[idx].clone()
        for f in range(n_frames):
            off = f * 15
            for a_i, b_i in ((off + 6, off + 7), (off + 9, off + 10)):
                x = vv[:, a_i].clone()
                y = vv[:, b_i].clone()
                for _ in range(k % 4):
                    x, y = y, -x
                if flip:
                    x = -x
                vv[:, a_i] = x
                vv[:, b_i] = y
        out_vec[idx] = vv

        perm = torch.tensor(env_to_aug, dtype=torch.long, device=device)
        out_acts[idx] = perm[acts[idx]]
        m_new = torch.zeros_like(masks[idx])
        m_new[:, perm] = masks[idx]
        out_masks[idx] = m_new

    return out_vis, out_vec, out_acts, out_masks


class D4SymmetryWrapper(gym.Wrapper):
    """Exact 8-fold dihedral (D4) symmetry augmentation per episode (RAD / Equivariant RL)."""

    def __init__(
        self,
        env: gym.Env,
        seed: int = 0,
        fixed_sym: int | None = None,
        enemy_aware_shoot: bool = False,
    ):
        super().__init__(env)
        self._rng = np.random.RandomState(seed)
        self._fixed_sym = fixed_sym
        self._sym_idx = 0 if fixed_sym is None else int(fixed_sym) % 8
        self._enemy_aware_shoot = bool(enemy_aware_shoot)

    def _transform_obs(self, obs):
        k, flip, _, _ = D4_SYMMETRIES[self._sym_idx]
        vis = np.rot90(obs["visual"], k=k, axes=(1, 2))
        if flip:
            vis = np.flip(vis, axis=2)
        vis = np.ascontiguousarray(vis)

        vec = obs["vector"].copy()
        gx, gy = _transform_vec2(vec[6], vec[7], k, flip)
        vec[6], vec[7] = gx, gy
        lx, ly = _transform_vec2(vec[9], vec[10], k, flip)
        vec[9], vec[10] = lx, ly
        return {"visual": vis, "vector": vec}

    def reset(self, *, seed=None, options=None):
        if self._fixed_sym is None:
            self._sym_idx = int(self._rng.randint(8))
        else:
            self._sym_idx = int(self._fixed_sym) % 8
        obs, info = self.env.reset(seed=seed, options=options)
        return self._transform_obs(obs), info

    def step(self, action):
        _, _, _, aug_to_env = D4_SYMMETRIES[self._sym_idx]
        env_action = aug_to_env[int(action)]
        obs, reward, term, trunc, info = self.env.step(env_action)
        return self._transform_obs(obs), reward, term, trunc, info

    def action_masks(self) -> np.ndarray:
        _, _, env_to_aug, _ = D4_SYMMETRIES[self._sym_idx]
        base_mask = _delegate_action_mask(self.env, enemy_aware_shoot=self._enemy_aware_shoot)
        out = np.zeros(10, dtype=bool)
        for a_env, a_aug in enumerate(env_to_aug):
            out[a_aug] = base_mask[a_env]
        return out
