"""Neural policy/value architecture and 22-macro-action mapping.

Phase 1 implements the observation encoders, linear fusion, GRU recurrent core,
categorical macro-action policy head (22 actions -> MultiBinary(9)), and value head.
Phase 2 adds the 31x31 ego occupancy grid ConvGRU and masked entity attention.
Phase 3 adds forward, inverse, and RND curiosity heads.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .obs import NUM_ENTITY_TYPES, NUM_RAY_HIT_TYPES, VITALS_DIM

# Button order from env/doom_env/spaces.py:
# [0:MOVE_FORWARD, 1:MOVE_BACKWARD, 2:MOVE_LEFT, 3:MOVE_RIGHT,
#  4:TURN_LEFT, 5:TURN_RIGHT, 6:ATTACK, 7:USE, 8:SELECT_NEXT_WEAPON]
MACRO_ACTION_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("NOOP",                       (0, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("FORWARD",                    (1, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("BACKWARD",                   (0, 1, 0, 0, 0, 0, 0, 0, 0)),
    ("STRAFE_LEFT",                (0, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("STRAFE_RIGHT",               (0, 0, 0, 1, 0, 0, 0, 0, 0)),
    ("TURN_LEFT",                  (0, 0, 0, 0, 1, 0, 0, 0, 0)),
    ("TURN_RIGHT",                 (0, 0, 0, 0, 0, 1, 0, 0, 0)),
    ("FORWARD_TURN_LEFT",          (1, 0, 0, 0, 1, 0, 0, 0, 0)),
    ("FORWARD_TURN_RIGHT",         (1, 0, 0, 0, 0, 1, 0, 0, 0)),
    ("FORWARD_STRAFE_LEFT",        (1, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("FORWARD_STRAFE_RIGHT",       (1, 0, 0, 1, 0, 0, 0, 0, 0)),
    ("ATTACK",                     (0, 0, 0, 0, 0, 0, 1, 0, 0)),
    ("FORWARD_ATTACK",             (1, 0, 0, 0, 0, 0, 1, 0, 0)),
    ("BACKWARD_ATTACK",            (0, 1, 0, 0, 0, 0, 1, 0, 0)),
    ("STRAFE_LEFT_ATTACK",         (0, 0, 1, 0, 0, 0, 1, 0, 0)),
    ("STRAFE_RIGHT_ATTACK",        (0, 0, 0, 1, 0, 0, 1, 0, 0)),
    ("TURN_LEFT_ATTACK",           (0, 0, 0, 0, 1, 0, 1, 0, 0)),
    ("TURN_RIGHT_ATTACK",          (0, 0, 0, 0, 0, 1, 1, 0, 0)),
    ("FORWARD_TURN_LEFT_ATTACK",   (1, 0, 0, 0, 1, 0, 1, 0, 0)),
    ("FORWARD_TURN_RIGHT_ATTACK",  (1, 0, 0, 0, 0, 1, 1, 0, 0)),
    ("USE",                        (0, 0, 0, 0, 0, 0, 0, 1, 0)),
    ("SELECT_NEXT_WEAPON",         (0, 0, 0, 0, 0, 0, 0, 0, 1)),
)

NUM_MACRO_ACTIONS = len(MACRO_ACTION_SPECS)
MACRO_ACTION_NAMES = tuple(name for name, _ in MACRO_ACTION_SPECS)
MACRO_ACTIONS = np.array([vec for _, vec in MACRO_ACTION_SPECS], dtype=np.int8)


def macro_to_buttons(action_indices: np.ndarray | torch.Tensor | int) -> np.ndarray:
    """Map scalar or array of macro-action indices to MultiBinary(9) button array(s)."""
    idx = np.asarray(action_indices, dtype=np.int64)
    return MACRO_ACTIONS[idx]


def _init_linear(layer: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class RayEncoder(nn.Module):
    """Circular 1D CNN over 64 ego-centric 360-degree rays -> 128-d embedding."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        in_ch = 1 + NUM_RAY_HIT_TYPES
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.ReLU(),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(rays))


class VitalsEncoder(nn.Module):
    """MLP over 17-d vitals vector -> 64-d embedding."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(VITALS_DIM, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
            nn.ReLU(),
        )

    def forward(self, vitals: torch.Tensor) -> torch.Tensor:
        return self.net(vitals)


class EntityEncoder(nn.Module):
    """Per-entity MLP with masked mean+max pooling -> 96-d embedding.

    Phase 2 upgrades the pooling step with masked self-attention while keeping the
    exact same forward signature and output dimension.
    """

    def __init__(self, out_dim: int = 96):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, 16)
        self.mlp = nn.Sequential(
            nn.Linear(5 + 16, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
            nn.ReLU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        features: torch.Tensor,
        entity_type: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([features, self.type_emb(entity_type)], dim=-1)  # (B, 32, 21)
        h = self.mlp(x)  # (B, 32, D)

        m = mask.unsqueeze(-1)  # (B, 32, 1)
        m_float = m.to(h.dtype)
        denom = m_float.sum(dim=1).clamp(min=1.0)
        mean_pool = (h * m_float).sum(dim=1) / denom

        # Masked max pool; slots with all-masked entities fall back to 0.
        any_valid = mask.any(dim=1, keepdim=True)
        h_masked = h.masked_fill(~m, -1e9)
        max_pool = torch.where(any_valid, h_masked.max(dim=1).values, torch.zeros_like(mean_pool))

        pooled = self.out_proj(torch.cat([mean_pool, max_pool], dim=-1))
        return pooled * any_valid.to(pooled.dtype)


class DepthEncoder(nn.Module):
    """Lightweight CNN over 120x160 depth buffer -> 64-d embedding."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 5)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 5, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(depth))


class DoomActorCritic(nn.Module):
    """Recurrent actor-critic for ego-centric ViZDoom observations."""

    def __init__(
        self,
        *,
        use_depth: bool = False,
        hidden_dim: int = 256,
        num_actions: int = NUM_MACRO_ACTIONS,
    ):
        super().__init__()
        self.use_depth = use_depth
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        self.ray_encoder = RayEncoder(128)
        self.entity_encoder = EntityEncoder(96)
        self.vitals_encoder = VitalsEncoder(64)
        concat_dim = 128 + 96 + 64

        self.depth_encoder: DepthEncoder | None = None
        if use_depth:
            self.depth_encoder = DepthEncoder(64)
            concat_dim += 64

        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

        self.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))
        _init_linear(self.policy_head, gain=0.01)
        _init_linear(self.value_head, gain=1.0)

    def init_hidden(self, batch_size: int = 1, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode flattened batch (N, ...) into fused pre-GRU features (N, hidden_dim)."""
        feats = [
            self.ray_encoder(obs["rays"]),
            self.entity_encoder(obs["entity_features"], obs["entity_type"], obs["entity_mask"]),
            self.vitals_encoder(obs["vitals"]),
        ]
        if self.depth_encoder is not None:
            feats.append(self.depth_encoder(obs["depth"]))
        return self.fusion(torch.cat(feats, dim=-1))

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for single-step (B, ...) or sequence (T, B, ...) observations.

        Args:
            obs: dict of tensors from `obs.encode_obs`, with shape (B, ...) or (T, B, ...).
            hidden: GRU hidden state of shape (1, B, hidden_dim). Defaults to zeros.
            done: optional bool/float episode-reset mask of shape (B,) or (T, B).
                  When True at step t, hidden state entering step t is zeroed.

        Returns:
            logits: (B, num_actions) or (T, B, num_actions)
            value:  (B,) or (T, B)
            next_hidden: (1, B, hidden_dim)
        """
        is_seq = obs["vitals"].ndim == 3
        if not is_seq:
            b = obs["vitals"].shape[0]
            if hidden is None:
                hidden = self.init_hidden(b, device=obs["vitals"].device)
            if done is not None:
                keep = (~done.bool()).to(hidden.dtype).view(1, b, 1)
                hidden = hidden * keep
            z = self.encode(obs).unsqueeze(0)  # (1, B, D)
            gru_out, next_hidden = self.gru(z, hidden)
            h = gru_out.squeeze(0)  # (B, D)
            return self.policy_head(h), self.value_head(h).squeeze(-1), next_hidden

        t_len, b = obs["vitals"].shape[:2]
        if hidden is None:
            hidden = self.init_hidden(b, device=obs["vitals"].device)

        flat_obs = {k: v.reshape(t_len * b, *v.shape[2:]) for k, v in obs.items()}
        z_seq = self.encode(flat_obs).view(t_len, b, self.hidden_dim)

        if done is None:
            gru_out, next_hidden = self.gru(z_seq, hidden)
        else:
            done_bool = done.bool()
            outs = []
            h_cur = hidden
            for t in range(t_len):
                if done_bool[t].any():
                    keep = (~done_bool[t]).to(h_cur.dtype).view(1, b, 1)
                    h_cur = h_cur * keep
                out_t, h_cur = self.gru(z_seq[t : t + 1], h_cur)
                outs.append(out_t)
            gru_out = torch.cat(outs, dim=0)
            next_hidden = h_cur

        return self.policy_head(gru_out), self.value_head(gru_out).squeeze(-1), next_hidden

    @torch.no_grad()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or pick greedy macro-action for single-step batch (B, ...)."""
        logits, value, next_hidden = self.forward(obs, hidden=hidden)
        dist = Categorical(logits=logits)
        action_idx = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action_idx)
        buttons = macro_to_buttons(action_idx.cpu().numpy())
        return action_idx, buttons, log_prob, value, next_hidden
