"""Neural policy/value architecture and 22-macro-action mapping.

Phase 1: observation encoders, linear fusion, GRU recurrent core, 22 macro-action head, value head.
Phase 2: 31x31 ray-splat ego occupancy grid + 24ch ConvGRU spatial memory, and masked entity
self-attention (NaN-safe via learned [CLS] query token).
Phase 3: forward dynamics, inverse action, and RND curiosity heads.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .obs import NUM_ENTITY_TYPES, NUM_RAY_HIT_TYPES, NUM_RAYS, OBS_NORM_STATS, RND_FEATURE_DIM, VITALS_DIM, flatten_rnd_features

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
    ("FORWARD_USE",                (1, 0, 0, 0, 0, 0, 0, 1, 0)),
    ("SELECT_NEXT_WEAPON",         (0, 0, 0, 0, 0, 0, 0, 0, 1)),
)

NUM_MACRO_ACTIONS = len(MACRO_ACTION_SPECS)
MACRO_ACTION_NAMES = tuple(name for name, _ in MACRO_ACTION_SPECS)
MACRO_ACTIONS = np.array([vec for _, vec in MACRO_ACTION_SPECS], dtype=np.int8)

EGO_GRID_SIZE = 31
EGO_GRID_CHANNELS = 6  # free_space, wall, door, locked_door, enemy, item
SPATIAL_MEM_CHANNELS = 24
SPATIAL_MEM_GRID = 16  # 31x31 downsampled by stride-2 conv -> 16x16
TURN_RADIANS_PER_STEP = math.radians(14.0625)
HIDDEN_CELL_UNITS = 136.0  # 31-cell ego grid spans ~2048 units; 16-cell memory ~136/cell

MODEL_CONTRACT_VERSION = "1.0.0"
ARCHITECTURE_SPEC: dict[str, object] = {
    "version": MODEL_CONTRACT_VERSION,
    "num_rays": NUM_RAYS,
    "num_ray_hit_types": NUM_RAY_HIT_TYPES,
    "num_entity_types": NUM_ENTITY_TYPES,
    "vitals_dim": VITALS_DIM,
    "ego_grid_size": EGO_GRID_SIZE,
    "ego_grid_channels": EGO_GRID_CHANNELS,
    "spatial_channels": SPATIAL_MEM_CHANNELS,
    "spatial_grid": SPATIAL_MEM_GRID,
    "hidden_dim": 256,
    "num_actions": NUM_MACRO_ACTIONS,
    "obs_norm_stats": OBS_NORM_STATS,
}


class RecurrentState(NamedTuple):
    """Combined recurrent state for DoomActorCritic."""

    gru: torch.Tensor      # (1, B, hidden_dim)
    spatial: torch.Tensor  # (B, 24, 16, 16)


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


class RaySplatGrid(nn.Module):
    """Vectorized splat of 64 ego-centric rays onto a 31x31 occupancy grid.

    Channels (6): [free_space, wall, door, locked_door, enemy, item].
    Player sits at center (15, 15); ray 0 (straight ahead) points toward row 0;
    ray 16 (90 deg left) points toward col 0.
    """

    def __init__(self, grid_size: int = EGO_GRID_SIZE, num_bins: int = 15):
        super().__init__()
        self.grid_size = grid_size
        self.num_bins = num_bins
        center = grid_size // 2

        angles = np.linspace(0.0, 2.0 * np.pi, NUM_RAYS, endpoint=False)
        radii = np.arange(1, num_bins + 1, dtype=np.float32) / float(num_bins)  # (15,)

        # (64, 15) cell coordinates
        rows = np.rint(center - center * np.outer(np.cos(angles), radii)).astype(np.int64)
        cols = np.rint(center - center * np.outer(np.sin(angles), radii)).astype(np.int64)
        rows = np.clip(rows, 0, grid_size - 1)
        cols = np.clip(cols, 0, grid_size - 1)
        flat_idx = rows * grid_size + cols  # (64, 15)

        self.register_buffer("sample_radii", torch.from_numpy(radii).view(1, 1, num_bins))
        self.register_buffer("sample_flat_idx", torch.from_numpy(flat_idx))
        self.register_buffer("ray_arange", torch.arange(NUM_RAYS, dtype=torch.long))

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        """Convert (N, 7, 64) rays into (N, 6, 31, 31) occupancy grid."""
        n = rays.shape[0]
        g2 = self.grid_size * self.grid_size
        dist = rays[:, 0, :]  # (N, 64)
        hit_types = rays[:, 2:7, :]  # (N, 5, 64): wall, door, locked_door, enemy, item

        # Free space: radial bins strictly closer than hit distance.
        free_mask = (self.sample_radii < dist.unsqueeze(-1)).to(rays.dtype)  # (N, 64, 15)
        free_grid = rays.new_zeros((n, g2))
        free_idx = self.sample_flat_idx.reshape(1, -1).expand(n, -1)  # (N, 960)
        free_grid.scatter_add_(1, free_idx, free_mask.reshape(n, -1))
        free_grid = free_grid.clamp_(0.0, 1.0).unsqueeze(1)  # (N, 1, g2)

        # Endpoint splat for hit_type in 1..5.
        hit_bin = torch.clamp((dist * self.num_bins).round().to(torch.long) - 1, 0, self.num_bins - 1)
        end_idx = self.sample_flat_idx[self.ray_arange.unsqueeze(0), hit_bin]  # (N, 64)
        hit_grid = rays.new_zeros((n, 5, g2))
        hit_grid.scatter_add_(2, end_idx.unsqueeze(1).expand(-1, 5, -1), hit_types)
        hit_grid.clamp_(0.0, 1.0)

        return torch.cat([free_grid, hit_grid], dim=1).view(n, EGO_GRID_CHANNELS, self.grid_size, self.grid_size)


class ConvGRUCell(nn.Module):
    """2D Convolutional GRU cell for spatial ego-grid memory."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv_gates = nn.Conv2d(in_channels + hidden_channels, 2 * hidden_channels, kernel_size, padding=padding)
        self.conv_cand = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size, padding=padding)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.conv_gates(torch.cat([x, h], dim=1)))
        z, r = gates.chunk(2, dim=1)
        cand = torch.tanh(self.conv_cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * cand


class SpatialMemoryEncoder(nn.Module):
    """31x31 ray-splat occupancy grid -> stride-2 stem -> 24ch ConvGRU -> 96-d embedding."""

    def __init__(self, hidden_channels: int = SPATIAL_MEM_CHANNELS, out_dim: int = 96):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.splat = RaySplatGrid()
        self.stem = nn.Sequential(
            nn.Conv2d(EGO_GRID_CHANNELS, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.conv_gru = ConvGRUCell(16, hidden_channels, kernel_size=3)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(32 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def encode_grid(self, rays: torch.Tensor) -> torch.Tensor:
        """Compute spatial stem features (N, 16, 16, 16) from rays (N, 7, 64)."""
        return self.stem(self.splat(rays))

    def step_from_stem(
        self, stem_feat: torch.Tensor, h_spatial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_next = self.conv_gru(stem_feat, h_spatial)
        return self.head(h_next), h_next

    def forward(
        self, rays: torch.Tensor, h_spatial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.step_from_stem(self.encode_grid(rays), h_spatial)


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
    """Per-entity MLP + masked multi-head self-attention -> 96-d embedding.

    Prepends a learned [CLS] query token that is always unmasked so attention
    remains strictly NaN-free even when zero entities are visible.
    """

    def __init__(self, out_dim: int = 96, num_heads: int = 4):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, 16)
        self.mlp = nn.Sequential(
            nn.Linear(5 + 16, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, out_dim))
        nn.init.normal_(self.cls_token, std=0.02)

        self.norm1 = nn.LayerNorm(out_dim)
        self.attn = nn.MultiheadAttention(out_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.ReLU(),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.out_norm = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        features: torch.Tensor,
        entity_type: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b = features.shape[0]
        x = torch.cat([features, self.type_emb(entity_type)], dim=-1)  # (B, 32, 21)
        ent = self.mlp(x) * mask.unsqueeze(-1).to(x.dtype)  # (B, 32, D)

        cls = self.cls_token.expand(b, -1, -1)  # (B, 1, D)
        tokens = torch.cat([cls, ent], dim=1)  # (B, 33, D)

        cls_valid = torch.ones((b, 1), dtype=torch.bool, device=mask.device)
        key_padding_mask = ~torch.cat([cls_valid, mask.bool()], dim=1)  # True = masked out

        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(
            t_norm, t_norm, t_norm, key_padding_mask=key_padding_mask, need_weights=False
        )
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return self.out_norm(tokens[:, 0, :])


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
    """Recurrent actor-critic with ego-grid ConvGRU and masked entity attention."""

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
        self.spatial_memory = SpatialMemoryEncoder(SPATIAL_MEM_CHANNELS, 96)
        # Half-open at init so the warp gets gradient; the model can close it.
        self.warp_gate = nn.Parameter(
            torch.full((1, SPATIAL_MEM_CHANNELS, 1, 1), 0.0)
        )
        self.entity_encoder = EntityEncoder(96)
        self.vitals_encoder = VitalsEncoder(64)
        concat_dim = 128 + 96 + 96 + 64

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

    def init_hidden(self, batch_size: int = 1, device: torch.device | str | None = None) -> RecurrentState:
        return RecurrentState(
            gru=torch.zeros(1, batch_size, self.hidden_dim, device=device),
            spatial=torch.zeros(
                batch_size, SPATIAL_MEM_CHANNELS, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID, device=device
            ),
        )

    def _warp_spatial(
        self,
        h_spatial: torch.Tensor,
        prev_buttons: torch.Tensor | None,
        vitals: torch.Tensor | None,
    ) -> torch.Tensor:
        """Rotate/shift ego-centric memory by the previous action.

        The ConvGRU memory is ego-centric. Without this, a turn rotates the
        world under the memory and smears every wall the agent has seen. The
        warp is gated and starts near identity so a bad estimate can be learned
        away instead of corrupting the state.
        """
        if prev_buttons is None:
            return h_spatial
        b = h_spatial.shape[0]
        prev = prev_buttons.to(h_spatial.dtype).reshape(b, -1)
        turn = (prev[:, 4] - prev[:, 5]) * TURN_RADIANS_PER_STEP
        if vitals is None:
            forward = prev[:, 0] - prev[:, 1]
            right = prev[:, 3] - prev[:, 2]
        else:
            v = vitals.to(h_spatial.dtype).reshape(b, -1)
            forward = v[:, 14] * 4.0 / HIDDEN_CELL_UNITS
            right = v[:, 15] * 4.0 / HIDDEN_CELL_UNITS
        cell = 2.0 / float(SPATIAL_MEM_GRID)
        cos = torch.cos(turn)
        sin = torch.sin(turn)
        theta = torch.zeros((b, 2, 3), dtype=h_spatial.dtype, device=h_spatial.device)
        theta[:, 0, 0] = cos
        theta[:, 0, 1] = -sin
        theta[:, 0, 2] = right * cell
        theta[:, 1, 0] = sin
        theta[:, 1, 1] = cos
        theta[:, 1, 2] = -forward * cell
        grid = F.affine_grid(theta, h_spatial.shape, align_corners=False)
        warped = F.grid_sample(h_spatial, grid, align_corners=False, padding_mode="zeros")
        gate = torch.sigmoid(self.warp_gate)
        return h_spatial + gate * (warped - h_spatial)

    def _encode_static(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode non-recurrent per-step branches for flattened batch (N, ...)."""
        ray_feat = self.ray_encoder(obs["rays"])
        stem_feat = self.spatial_memory.encode_grid(obs["rays"])
        ent_feat = self.entity_encoder(obs["entity_features"], obs["entity_type"], obs["entity_mask"])
        vit_feat = self.vitals_encoder(obs["vitals"])
        parts = [ray_feat, ent_feat, vit_feat]
        if self.depth_encoder is not None:
            parts.append(self.depth_encoder(obs["depth"]))
        static_feat = torch.cat(parts, dim=-1)
        return ray_feat, stem_feat, static_feat, ent_feat

    def encode_with_latent(
        self,
        obs: dict[str, torch.Tensor],
        hidden: RecurrentState | tuple[torch.Tensor, torch.Tensor] | None = None,
        done: torch.Tensor | None = None,
        prev_buttons: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RecurrentState, torch.Tensor]:
        """Forward pass returning (logits, value, next_hidden, fused_latent)."""
        is_seq = obs["vitals"].ndim == 3
        if not is_seq:
            b = obs["vitals"].shape[0]
            if hidden is None:
                h_gru, h_spatial = self.init_hidden(b, device=obs["vitals"].device)
            else:
                h_gru, h_spatial = hidden
            if done is not None:
                keep_b = (~done.bool()).to(h_gru.dtype)
                h_gru = h_gru * keep_b.view(1, b, 1)
                h_spatial = h_spatial * keep_b.view(b, 1, 1, 1)
            h_spatial = self._warp_spatial(h_spatial, prev_buttons, obs["vitals"])

            ray_feat = self.ray_encoder(obs["rays"])
            spatial_feat, next_spatial = self.spatial_memory(obs["rays"], h_spatial)
            ent_feat = self.entity_encoder(obs["entity_features"], obs["entity_type"], obs["entity_mask"])
            vit_feat = self.vitals_encoder(obs["vitals"])
            parts = [ray_feat, spatial_feat, ent_feat, vit_feat]
            if self.depth_encoder is not None:
                parts.append(self.depth_encoder(obs["depth"]))

            z_fused = self.fusion(torch.cat(parts, dim=-1))
            gru_out, next_gru = self.gru(z_fused.unsqueeze(0), h_gru)
            h = gru_out.squeeze(0)
            return self.policy_head(h), self.value_head(h).squeeze(-1), RecurrentState(next_gru, next_spatial), z_fused

        t_len, b = obs["vitals"].shape[:2]
        if hidden is None:
            h_gru, h_spatial = self.init_hidden(b, device=obs["vitals"].device)
        else:
            h_gru, h_spatial = hidden

        flat_obs = {k: v.reshape(t_len * b, *v.shape[2:]) for k, v in obs.items()}
        ray_feat = self.ray_encoder(flat_obs["rays"]).view(t_len, b, -1)
        stem_seq = self.spatial_memory.encode_grid(flat_obs["rays"]).view(
            t_len, b, 16, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID
        )
        ent_feat = self.entity_encoder(
            flat_obs["entity_features"], flat_obs["entity_type"], flat_obs["entity_mask"]
        ).view(t_len, b, -1)
        vit_feat = self.vitals_encoder(flat_obs["vitals"]).view(t_len, b, -1)
        depth_feat = (
            self.depth_encoder(flat_obs["depth"]).view(t_len, b, -1)
            if self.depth_encoder is not None
            else None
        )

        done_bool = done.bool() if done is not None else None
        spatial_feats = []
        h_sp = h_spatial
        vitals_seq = obs["vitals"]
        for t in range(t_len):
            if done_bool is not None and done_bool[t].any():
                keep_sp = (~done_bool[t]).to(h_sp.dtype).view(b, 1, 1, 1)
                h_sp = h_sp * keep_sp
            h_sp = self._warp_spatial(
                h_sp,
                None if prev_buttons is None else prev_buttons[t],
                vitals_seq[t],
            )
            sp_t, h_sp = self.spatial_memory.step_from_stem(stem_seq[t], h_sp)
            spatial_feats.append(sp_t)
        spatial_seq = torch.stack(spatial_feats, dim=0)  # (T, B, 96)

        parts = [ray_feat, spatial_seq, ent_feat, vit_feat]
        if depth_feat is not None:
            parts.append(depth_feat)
        z_seq = self.fusion(torch.cat(parts, dim=-1))

        if done_bool is None:
            gru_out, next_gru = self.gru(z_seq, h_gru)
        else:
            outs = []
            h_cur = h_gru
            for t in range(t_len):
                if done_bool[t].any():
                    keep_g = (~done_bool[t]).to(h_cur.dtype).view(1, b, 1)
                    h_cur = h_cur * keep_g
                out_t, h_cur = self.gru(z_seq[t : t + 1], h_cur)
                outs.append(out_t)
            gru_out = torch.cat(outs, dim=0)
            next_gru = h_cur

        return (
            self.policy_head(gru_out),
            self.value_head(gru_out).squeeze(-1),
            RecurrentState(next_gru, h_sp),
            z_seq,
        )

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        hidden: RecurrentState | tuple[torch.Tensor, torch.Tensor] | None = None,
        done: torch.Tensor | None = None,
        prev_buttons: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RecurrentState]:
        """Forward pass for single-step (B, ...) or sequence (T, B, ...) observations.

        Args:
            obs: dict of tensors from `obs.encode_obs`, with shape (B, ...) or (T, B, ...).
            hidden: `RecurrentState(gru, spatial)` or None (defaults to zeros).
            done: optional bool/float episode-reset mask of shape (B,) or (T, B).
                  When True at step t, both recurrent states entering step t are zeroed.
            prev_buttons: optional (B, 9) or (T, B, 9) previous action, used to
                  rotate/translate the ego-centric spatial memory.
        """
        logits, value, next_hidden, _ = self.encode_with_latent(
            obs, hidden=hidden, done=done, prev_buttons=prev_buttons
        )
        return logits, value, next_hidden

    @torch.no_grad()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        hidden: RecurrentState | tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        deterministic: bool = False,
        prev_buttons: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor, RecurrentState]:
        """Sample or pick greedy macro-action for single-step batch (B, ...)."""
        logits, value, next_hidden = self.forward(
            obs, hidden=hidden, prev_buttons=prev_buttons
        )
        dist = Categorical(logits=logits)
        action_idx = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action_idx)
        buttons = macro_to_buttons(action_idx.cpu().numpy())
        return action_idx, buttons, log_prob, value, next_hidden


class RunningMeanStd(nn.Module):
    """Welford/parallel running mean and variance stored as module buffers."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, *self.mean.shape).to(torch.float32)
        if flat.shape[0] == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -clip, clip)


class RNDModule(nn.Module):
    """Random Network Distillation over stationary (rays, vitals) observations."""

    def __init__(self, in_dim: int = RND_FEATURE_DIM, out_dim: int = 128):
        super().__init__()
        self.obs_rms = RunningMeanStd((in_dim,))
        self.target = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, out_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
        )
        self.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))
        for p in self.target.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        *,
        update_stats: bool = True,
    ) -> torch.Tensor:
        """Compute per-sample RND prediction error with shape matching obs leading dims."""
        x = flatten_rnd_features(obs)
        if update_stats and self.training:
            self.obs_rms.update(x)
        x_norm = self.obs_rms.normalize(x)
        with torch.no_grad():
            tgt = self.target(x_norm)
        pred = self.predictor(x_norm)
        return 0.5 * (pred - tgt).pow(2).mean(dim=-1)


class ForwardDynamicsHead(nn.Module):
    """Predicts next fused latent z_{t+1} from (z_t, macro_action_t)."""

    def __init__(self, feat_dim: int = 256, num_actions: int = NUM_MACRO_ACTIONS):
        super().__init__()
        self.num_actions = num_actions
        self.net = nn.Sequential(
            nn.Linear(feat_dim + num_actions, 256),
            nn.ReLU(),
            nn.Linear(256, feat_dim),
        )
        self.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))

    def forward(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        a_onehot = F.one_hot(actions.long(), num_classes=self.num_actions).to(z_t.dtype)
        return self.net(torch.cat([z_t, a_onehot], dim=-1))

    def loss(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        z_next: torch.Tensor,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred = self.forward(z_t, actions)
        err = 0.5 * (pred - z_next.detach()).pow(2).mean(dim=-1)
        if done is not None:
            valid = (~done.bool()).to(err.dtype)
            err = err * valid
            mean_loss = err.sum() / valid.sum().clamp(min=1.0)
        else:
            mean_loss = err.mean()
        return err, mean_loss


class InverseDynamicsHead(nn.Module):
    """Predicts macro_action_t logits from (z_t, z_{t+1}) transition pair."""

    def __init__(self, feat_dim: int = 256, num_actions: int = NUM_MACRO_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )
        self.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next], dim=-1))

    def loss(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        actions: torch.Tensor,
        done: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward(z_t, z_next)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), actions.reshape(-1).long(), reduction="none")
        ce = ce.view_as(actions)
        if done is not None:
            valid = (~done.bool()).to(ce.dtype)
            return (ce * valid).sum() / valid.sum().clamp(min=1.0)
        return ce.mean()


class CuriosityModule(nn.Module):
    """Bundled auxiliary & curiosity module: RND + Forward + Inverse dynamics."""

    def __init__(
        self,
        *,
        feat_dim: int = 256,
        num_actions: int = NUM_MACRO_ACTIONS,
        rnd_in_dim: int = RND_FEATURE_DIM,
        rnd_out_dim: int = 128,
        rnd_weight: float = 1.0,
        forward_weight: float = 0.2,
        inverse_weight: float = 0.2,
    ):
        super().__init__()
        self.rnd = RNDModule(rnd_in_dim, rnd_out_dim)
        self.forward_head = ForwardDynamicsHead(feat_dim, num_actions)
        self.inverse_head = InverseDynamicsHead(feat_dim, num_actions)
        self.rnd_weight = rnd_weight
        self.forward_weight = forward_weight
        self.inverse_weight = inverse_weight

    def forward(
        self,
        obs_t: dict[str, torch.Tensor],
        actions: torch.Tensor,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        done: torch.Tensor | None = None,
        *,
        update_stats: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute RND error, forward/inverse dynamics losses, and raw intrinsic reward."""
        rnd_err = self.rnd(obs_t, update_stats=update_stats)
        rnd_loss = rnd_err.mean()
        fwd_err, fwd_loss = self.forward_head.loss(z_t, actions, z_next, done=done)
        inv_loss = self.inverse_head.loss(z_t, z_next, actions, done=done)
        total = self.rnd_weight * rnd_loss + self.forward_weight * fwd_loss + self.inverse_weight * inv_loss
        return {
            "rnd_error": rnd_err.detach(),
            "forward_error": fwd_err.detach(),
            "intrinsic_reward": (rnd_err + self.forward_weight * fwd_err).detach(),
            "rnd_loss": rnd_loss,
            "forward_loss": fwd_loss,
            "inverse_loss": inv_loss,
            "total_loss": total,
        }
