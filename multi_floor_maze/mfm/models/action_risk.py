"""Observation-only immediate HP-loss prediction for a frozen maze policy."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from mfm.env.observation import N_CHANNELS, N_VEC


# Trap, patrol, chaser, sniper, projectile and laser channels in the latest frame.
HAZARD_CHANNELS = (1, 10, 11, 12, 13, 14)
ACTION_COUNT = 10


def has_visible_hazard(obs):
    latest = obs["visual"][-N_CHANNELS:]
    return bool(np.any(latest[list(HAZARD_CHANNELS)]))


class ActionRiskHead(nn.Module):
    """Estimate the probability of HP loss for each valid action."""

    def __init__(self, frame_stack, side):
        super().__init__()
        self.frame_stack = frame_stack
        self.side = side
        self.encoder = nn.Sequential(
            nn.Conv2d(N_CHANNELS * frame_stack, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.output = nn.Sequential(
            nn.Linear(24 * side * side + N_VEC * frame_stack, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_COUNT),
        )

    def forward(self, visual, vector):
        return self.output(torch.cat((self.encoder(visual), vector), dim=1))


class ActionRiskReranker:
    """Apply a risk penalty only to plausible policy actions at low HP."""

    def __init__(self, head, strength):
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("Risk strength must be finite and nonnegative")
        self.head = head.eval()
        self.strength = strength

    @torch.inference_mode()
    def __call__(self, obs, probs, masks):
        masked_probs = np.where(masks, probs, -1.0)
        base_action = int(np.argmax(masked_probs))
        if self.strength == 0 or obs["vector"][-N_VEC] > 0 or not has_visible_hazard(obs):
            return base_action, False, False

        plausible = masks & (masked_probs >= 0.25 * masked_probs[base_action])
        if np.count_nonzero(plausible) < 2:
            return base_action, True, False
        visual = torch.as_tensor(obs["visual"], dtype=torch.float32).unsqueeze(0)
        vector = torch.as_tensor(obs["vector"], dtype=torch.float32).unsqueeze(0)
        risk = self.head(visual, vector).sigmoid().squeeze(0).numpy()
        score = np.log(np.maximum(probs, 1e-12)) - self.strength * risk
        action = int(np.argmax(np.where(plausible, score, -np.inf)))
        return action, True, action != base_action


def load_action_risk_head(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    head = ActionRiskHead(payload["frame_stack"], payload["side"])
    head.load_state_dict(payload["state_dict"])
    return head.eval()
