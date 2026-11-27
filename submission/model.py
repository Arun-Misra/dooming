"""Self-contained inference model and observation normaliser for evaluation.

Imports ONLY stdlib, ``numpy``, and ``torch`` (no ``training/`` or ``doom_env``).
Architecture, macro-action table, and normalisation constants match
``training/doomrl/models.py`` and ``training/doomrl/obs.py`` identically so
checkpoints saved during training load directly with exact numerical parity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RAYS = 64
NUM_RAY_HIT_TYPES = 6
MAX_ENTITIES = 32
ENTITY_FEATURE_DIM = 5
NUM_ENTITY_TYPES = 12
VITALS_DIM = 17
DEPTH_SHAPE = (120, 160)

EGO_GRID_SIZE = 31
EGO_GRID_CHANNELS = 6
SPATIAL_MEM_CHANNELS = 24
SPATIAL_MEM_GRID = 16
TURN_RADIANS_PER_STEP = math.radians(14.0625)
HIDDEN_CELL_UNITS = 136.0

# Persistent global map built online from rays + ego velocity odometry.
# Channels: 0 self trail, 1 wall, 2 door, 3 locked door, 4 enemy, 5 item.
GMAP_CHANNELS = 6
GMAP_SIZE = 96
GMAP_CELL_UNITS = 96.0
GMAP_POOL = 6

VITALS_SCALE = np.array(
    [
        100.0, 100.0, 7.0, 50.0, 100.0, 50.0, 25.0, 100.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20.0, 20.0, 20.0,
    ],
    dtype=np.float32,
)
ENTITY_SCALE = np.array([1.0, 1.0, 1.0, 20.0, 20.0], dtype=np.float32)

OBS_NORM_STATS: dict[str, Any] = {
    "vitals_scale": VITALS_SCALE.tolist(),
    "entity_scale": ENTITY_SCALE.tolist(),
    "depth_scale": 255.0,
    "clip_range": 10.0,
}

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
MACRO_ACTIONS = np.array([vec for _, vec in MACRO_ACTION_SPECS], dtype=np.int8)

MODEL_CONTRACT_VERSION = "1.0.0"
ARCHITECTURE_SPEC: dict[str, Any] = {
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
    """Combined recurrent state for DoomPolicy."""

    gru: torch.Tensor
    spatial: torch.Tensor
    gmap: torch.Tensor | None = None
    pose: torch.Tensor | None = None


def _to_tensor(arr: Any, dtype: torch.dtype, device: torch.device | str | None) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(arr), dtype=dtype, device=device)


def encode_obs(
    obs: dict[str, Any],
    device: torch.device | str | None = None,
    *,
    include_depth: bool = False,
    norm_stats: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Encode an observation dict using exported normalisation statistics."""
    stats = OBS_NORM_STATS if norm_stats is None else norm_stats
    clip = float(stats["clip_range"])

    vitals_raw = _to_tensor(obs["vitals"], torch.float32, device)
    unbatched = vitals_raw.ndim == 1
    if unbatched:
        vitals_raw = vitals_raw.unsqueeze(0)

    vitals_scale = torch.as_tensor(stats["vitals_scale"], dtype=torch.float32, device=vitals_raw.device)
    vitals = torch.clamp(vitals_raw / vitals_scale, -clip, clip)

    rays_dict = obs["rays"]
    ray_dist = _to_tensor(rays_dict["distance"], torch.float32, vitals.device)
    ray_type = _to_tensor(rays_dict["hit_type"], torch.int64, vitals.device)
    if unbatched:
        ray_dist = ray_dist.unsqueeze(0)
        ray_type = ray_type.unsqueeze(0)
    ray_dist = torch.clamp(ray_dist, 0.0, 1.0).unsqueeze(1)
    ray_type = torch.clamp(ray_type, 0, NUM_RAY_HIT_TYPES - 1)
    ray_onehot = F.one_hot(ray_type, num_classes=NUM_RAY_HIT_TYPES).permute(0, 2, 1).to(torch.float32)
    rays = torch.cat([ray_dist, ray_onehot], dim=1)

    ent_dict = obs["visible_entities"]
    ent_feat = _to_tensor(ent_dict["features"], torch.float32, vitals.device)
    ent_type = _to_tensor(ent_dict["entity_type"], torch.int64, vitals.device)
    ent_mask = _to_tensor(ent_dict["mask"], torch.bool, vitals.device)
    if unbatched:
        ent_feat = ent_feat.unsqueeze(0)
        ent_type = ent_type.unsqueeze(0)
        ent_mask = ent_mask.unsqueeze(0)

    ent_scale = torch.as_tensor(stats["entity_scale"], dtype=torch.float32, device=vitals.device)
    ent_feat = torch.clamp(ent_feat / ent_scale, -clip, clip)
    ent_feat = ent_feat * ent_mask.unsqueeze(-1).to(torch.float32)
    ent_type = torch.clamp(ent_type, 0, NUM_ENTITY_TYPES - 1) * ent_mask.to(torch.int64)

    out: dict[str, torch.Tensor] = {
        "rays": rays,
        "vitals": vitals,
        "entity_features": ent_feat,
        "entity_type": ent_type,
        "entity_mask": ent_mask,
    }
    if include_depth:
        depth = _to_tensor(obs["depth"], torch.float32, vitals.device)
        if unbatched:
            depth = depth.unsqueeze(0)
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        out["depth"] = torch.clamp(depth / float(stats["depth_scale"]), 0.0, 1.0)
    if "rgb" in obs:
        rgb = _to_tensor(obs["rgb"], torch.float32, vitals.device)
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        if rgb.ndim == 4 and rgb.shape[-1] == 3:
            rgb = rgb.permute(0, 3, 1, 2)
        if tuple(rgb.shape[-2:]) != (60, 80):
            rgb = F.interpolate(rgb, size=(60, 80), mode="area")
        out["rgb"] = torch.clamp(rgb / 255.0, 0.0, 1.0)
    return out


class RayEncoder(nn.Module):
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
    def __init__(self, grid_size: int = EGO_GRID_SIZE, num_bins: int = 15):
        super().__init__()
        self.grid_size = grid_size
        self.num_bins = num_bins
        center = grid_size // 2

        angles = np.linspace(0.0, 2.0 * np.pi, NUM_RAYS, endpoint=False)
        radii = np.arange(1, num_bins + 1, dtype=np.float32) / float(num_bins)
        rows = np.clip(np.rint(center - center * np.outer(np.cos(angles), radii)).astype(np.int64), 0, grid_size - 1)
        cols = np.clip(np.rint(center - center * np.outer(np.sin(angles), radii)).astype(np.int64), 0, grid_size - 1)
        flat_idx = rows * grid_size + cols

        self.register_buffer("sample_radii", torch.from_numpy(radii).view(1, 1, num_bins))
        self.register_buffer("sample_flat_idx", torch.from_numpy(flat_idx))
        self.register_buffer("ray_arange", torch.arange(NUM_RAYS, dtype=torch.long))

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        n = rays.shape[0]
        g2 = self.grid_size * self.grid_size
        dist = rays[:, 0, :]
        hit_types = rays[:, 2:7, :]

        free_mask = (self.sample_radii < dist.unsqueeze(-1)).to(rays.dtype)
        free_grid = rays.new_zeros((n, g2))
        free_idx = self.sample_flat_idx.reshape(1, -1).expand(n, -1)
        free_grid.scatter_add_(1, free_idx, free_mask.reshape(n, -1))
        free_grid = free_grid.clamp_(0.0, 1.0).unsqueeze(1)

        hit_bin = torch.clamp((dist * self.num_bins).round().to(torch.long) - 1, 0, self.num_bins - 1)
        end_idx = self.sample_flat_idx[self.ray_arange.unsqueeze(0), hit_bin]
        hit_grid = rays.new_zeros((n, 5, g2))
        hit_grid.scatter_add_(2, end_idx.unsqueeze(1).expand(-1, 5, -1), hit_types)
        hit_grid.clamp_(0.0, 1.0)

        return torch.cat([free_grid, hit_grid], dim=1).view(n, EGO_GRID_CHANNELS, self.grid_size, self.grid_size)


class ConvGRUCell(nn.Module):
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

    def forward(self, rays: torch.Tensor, h_spatial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_next = self.conv_gru(self.stem(self.splat(rays)), h_spatial)
        return self.head(h_next), h_next


class VitalsEncoder(nn.Module):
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
    def __init__(self, out_dim: int = 96, num_heads: int = 4):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_ENTITY_TYPES, 16)
        self.mlp = nn.Sequential(
            nn.Linear(5 + 16, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, out_dim))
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

    def forward(self, features: torch.Tensor, entity_type: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b = features.shape[0]
        x = torch.cat([features, self.type_emb(entity_type)], dim=-1)
        ent = self.mlp(x) * mask.unsqueeze(-1).to(x.dtype)
        tokens = torch.cat([self.cls_token.expand(b, -1, -1), ent], dim=1)
        cls_valid = torch.ones((b, 1), dtype=torch.bool, device=mask.device)
        key_padding_mask = ~torch.cat([cls_valid, mask.bool()], dim=1)

        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, key_padding_mask=key_padding_mask, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return self.out_norm(tokens[:, 0, :])


class DepthEncoder(nn.Module):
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


class DoomPolicy(nn.Module):
    """Self-contained inference copy of training.doomrl.models.DoomActorCritic."""

    def __init__(
        self,
        *,
        use_depth: bool = False,
        hidden_dim: int = 256,
        num_actions: int = NUM_MACRO_ACTIONS,
        gmap_channels: int = GMAP_CHANNELS,
        gmap_pool: int = GMAP_POOL,
        gmap_skip: bool = False,
        gmap_ent: bool = False,
        gmap_thick: bool = False,
    ):
        super().__init__()
        self.use_depth = use_depth
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.gmap_channels = gmap_channels
        self.gmap_pool = gmap_pool
        self.gmap_skip = gmap_skip
        self.gmap_ent = gmap_ent
        self.gmap_thick = gmap_thick

        self.ray_encoder = RayEncoder(128)
        self.spatial_memory = SpatialMemoryEncoder(SPATIAL_MEM_CHANNELS, 96)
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
        self.mlp_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.use_mlp_head = False
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.rgb_head = nn.Sequential(
            nn.Linear(hidden_dim + 64, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )
        self.use_rgb = False
        # A global-pooled map throws away *where* things are, which is exactly the
        # information needed to return to a key or a locked door. Keep a coarse
        # spatial layout (pool x pool cells) instead of a single average.
        gmap_flat = 48 * gmap_pool * gmap_pool
        self.gmap_encoder = nn.Sequential(
            nn.Conv2d(gmap_channels, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(gmap_pool),
            nn.Flatten(),
            nn.Linear(gmap_flat, 128),
            nn.ReLU(),
        )
        # The frozen GRU was not trained for exploration; give the map head the raw
        # ray and vitals features so "wall close ahead" and "I hold the red key" are
        # directly visible instead of having to survive a frozen recurrent state.
        head_in = hidden_dim + 128 + (128 + 64 if gmap_skip else 0) + (96 if gmap_ent else 0)
        self.gmap_head = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )
        self.use_gmap = False

    def _update_gmap(
        self,
        hidden: RecurrentState | None,
        obs: dict[str, torch.Tensor],
        prev_buttons: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the persistent world-frame occupancy map by one decision.

        Only the agent's own observations are used: 64 ego-centric range rays plus
        the observed ego velocity (vitals 14/15) and the commanded turn. No absolute
        pose, no map file.
        """
        vit = obs["vitals"]
        batch = vit.shape[0]
        dev = vit.device
        n = GMAP_SIZE
        half = n / 2.0
        gmap = getattr(hidden, "gmap", None) if hidden is not None else None
        pose = getattr(hidden, "pose", None) if hidden is not None else None
        if gmap is None:
            gmap = torch.zeros(batch, self.gmap_channels, n, n, device=dev)
        else:
            gmap = gmap.clone()
        if pose is None:
            pose = torch.zeros(batch, 3, device=dev)
        prev = torch.zeros(batch, 9, device=dev) if prev_buttons is None else prev_buttons

        # vitals are normalised by VITALS_SCALE; 14/15 are ego forward/right velocity.
        vf = vit[:, 14] * float(VITALS_SCALE[14])
        vr = vit[:, 15] * float(VITALS_SCALE[15])
        # Turn is commanded, not observed, so integrate the button edge with the
        # same radians/decision the actuator actually produces.
        heading = pose[:, 2] + (prev[:, 4] - prev[:, 5]) * TURN_RADIANS_PER_STEP
        # inverse of sensors.ego_rotate: vx = fwd*cos + right*sin, vy = fwd*sin - right*cos
        x = pose[:, 0] + (vf * torch.cos(heading) + vr * torch.sin(heading)) * 4.0
        y = pose[:, 1] + (vf * torch.sin(heading) - vr * torch.cos(heading)) * 4.0

        # Enemies move, so their marks fade; walls, doors, keys and the trail persist.
        gmap[:, 4].mul_(0.85)

        cx = (half + x / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        cy = (half + y / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        self_flat = (cy * n + cx).unsqueeze(1)
        dst = gmap[:, 0].reshape(batch, -1)
        dst.scatter_add_(1, self_flat, torch.ones_like(self_flat, dtype=dst.dtype))
        dst.clamp_(0.0, 1.0)

        rays = obs["rays"]
        dist = rays[:, 0, :]
        hit = rays[:, 1:, :].argmax(dim=1)

        # Clear door marks along every ray that now reaches past them (an opened door
        # stops being an obstacle) and clear the item under the agent (picked up).
        _k = 6
        _t = torch.linspace(0.15, 0.95, _k, device=dev).view(1, 1, _k)
        _ang = (torch.arange(64, device=dev, dtype=torch.float32)
                * (2.0 * math.pi / 64.0)).unsqueeze(0) + heading.unsqueeze(1)
        _reach = (dist * 1024.0).unsqueeze(2)
        _px = x.unsqueeze(1).unsqueeze(2) + torch.cos(_ang).unsqueeze(2) * _reach * _t
        _py = y.unsqueeze(1).unsqueeze(2) + torch.sin(_ang).unsqueeze(2) * _reach * _t
        _pcx = (half + _px / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        _pcy = (half + _py / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        _pflat = (_pcy * n + _pcx).reshape(batch, -1)
        _zero = torch.zeros_like(_pflat, dtype=gmap.dtype)
        for _ch in (2, 3):
            gmap[:, _ch].reshape(batch, -1).scatter_(1, _pflat, _zero)
        gmap[:, 5].reshape(batch, -1).scatter_(
            1, self_flat, torch.zeros_like(self_flat, dtype=gmap.dtype)
        )
        idx = torch.arange(64, device=dev, dtype=torch.float32)
        ang = idx * (2.0 * math.pi / 64.0)
        ang = ang.unsqueeze(0) + heading.unsqueeze(1)
        reach = dist * 1024.0
        ex = x.unsqueeze(1) + torch.cos(ang) * reach
        ey = y.unsqueeze(1) + torch.sin(ang) * reach
        inb = (
            (ex >= -half * GMAP_CELL_UNITS) & (ex < half * GMAP_CELL_UNITS)
            & (ey >= -half * GMAP_CELL_UNITS) & (ey < half * GMAP_CELL_UNITS)
        )
        ecx = (half + ex / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        ecy = (half + ey / GMAP_CELL_UNITS).round().long().clamp(0, n - 1)
        flat = ecy * n + ecx
        # one channel per semantic class so a locked door is not confused with a
        # normal door (rays classes: 1 wall, 2 door, 3 locked door, 4 enemy, 5 item)
        if self.gmap_thick:
            # A single endpoint cell is invisible after 16:1 pooling, and doors are
            # hit by few rays, so thicken obstacle hits to a plus shape.
            offs = torch.tensor([0, 1, -1, n, -n], device=dev, dtype=flat.dtype)
            flat = (flat.unsqueeze(-1) + offs).clamp(0, n * n - 1).reshape(batch, -1)
        for ch, cls in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5)):
            mask = ((hit == cls) & inb).to(gmap.dtype)
            if self.gmap_thick:
                mask = mask.unsqueeze(-1).expand(-1, -1, 5).reshape(batch, -1)
            dst = gmap[:, ch].reshape(batch, -1)
            dst.scatter_add_(1, flat, mask)
            dst.clamp_(0.0, 1.0)
        return gmap, torch.stack([x, y, heading], dim=-1)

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

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        hidden: RecurrentState | tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_buttons: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RecurrentState]:
        b = obs["vitals"].shape[0]
        if hidden is None:
            init = self.init_hidden(b, device=obs["vitals"].device)
            h_gru, h_spatial = init.gru, init.spatial
        else:
            h_gru, h_spatial = hidden.gru, hidden.spatial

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
        next_gmap = getattr(hidden, "gmap", None) if hidden is not None else None
        next_pose = getattr(hidden, "pose", None) if hidden is not None else None
        if self.use_gmap:
            next_gmap, next_pose = self._update_gmap(hidden, obs, prev_buttons)
            gfeat = self.gmap_encoder(next_gmap)
            feats = [h]
            if self.gmap_skip:
                feats += [ray_feat, vit_feat]
            if self.gmap_ent:
                feats.append(ent_feat)
            feats.append(gfeat)
            logits = self.gmap_head(torch.cat(feats, dim=-1))
        elif self.use_rgb and "rgb" in obs:
            rgb_feat = self.rgb_encoder(obs["rgb"])
            logits = self.rgb_head(torch.cat([h, rgb_feat], dim=-1))
        else:
            logits = self.mlp_head(h) if self.use_mlp_head else self.policy_head(h)
        return logits, self.value_head(h).squeeze(-1), RecurrentState(
            next_gru, next_spatial, next_gmap, next_pose
        )

    @torch.no_grad()
    def act_obs(
        self,
        observation: dict[str, Any],
        hidden: RecurrentState | None = None,
        *,
        norm_stats: dict[str, Any] | None = None,
        deterministic: bool = True,
        prev_buttons: np.ndarray | None = None,
        temperature: float = 1.0,
    ) -> tuple[np.ndarray, RecurrentState]:
        """Single-observation inference returning (MultiBinary(9), next_hidden)."""
        device = next(self.parameters()).device
        enc = encode_obs(
            observation,
            device=device,
            include_depth=self.use_depth,
            norm_stats=norm_stats,
        )
        prev_t = None if prev_buttons is None else torch.as_tensor(
            prev_buttons, dtype=torch.float32, device=device
        ).unsqueeze(0)
        logits, _, next_hidden = self.forward(enc, hidden=hidden, prev_buttons=prev_t)
        if temperature != 1.0:
            logits = logits / max(1e-3, float(temperature))
        if deterministic:
            idx = int(logits.argmax(dim=-1).item())
        else:
            idx = int(torch.distributions.Categorical(logits=logits).sample().item())
        return MACRO_ACTIONS[idx].copy(), next_hidden


def load_policy(
    weights_path: str | Path,
    *,
    norm_stats_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[DoomPolicy, dict[str, Any], np.ndarray]:
    """Load DoomPolicy state_dict and normalisation stats from a training checkpoint."""
    blob = torch.load(Path(weights_path), map_location=device, weights_only=False)
    if isinstance(blob, dict) and "model_state_dict" in blob:
        state_dict = blob["model_state_dict"]
        cfg = blob.get("model_config", {})
        norm_stats = blob.get("obs_norm_stats", OBS_NORM_STATS)
    elif isinstance(blob, dict):
        state_dict = blob
        cfg = {}
        norm_stats = OBS_NORM_STATS
    else:
        raise ValueError(f"Unsupported checkpoint payload in {weights_path}")

    if norm_stats_path is not None:
        meta = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))
        norm_stats = meta.get("norm", meta)

    policy = DoomPolicy(
        use_depth=bool(cfg.get("use_depth", any(k.startswith("depth_encoder.") for k in state_dict))),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        num_actions=int(cfg.get("num_actions", NUM_MACRO_ACTIONS)),
        gmap_channels=int(cfg.get("gmap_channels", GMAP_CHANNELS)),
        gmap_pool=int(cfg.get("gmap_pool", GMAP_POOL)),
        gmap_skip=bool(cfg.get("gmap_skip", False)),
        gmap_ent=bool(cfg.get("gmap_ent", False)),
        gmap_thick=bool(cfg.get("gmap_thick", False)),
    ).to(device)
    if isinstance(blob, dict):
        policy.use_mlp_head = bool(blob.get("use_mlp_head", False))
        policy.use_rgb = bool(blob.get("use_rgb", False))
        policy.use_gmap = bool(blob.get("use_gmap", False))
    current = policy.state_dict()
    missing: list[str] = []
    for key, value in state_dict.items():
        target = current.get(key)
        if target is None:
            missing.append(key)
            continue
        if target.shape == value.shape:
            target.copy_(value)
        elif key == "policy_head.weight" and value.shape[0] <= target.shape[0]:
            target[: value.shape[0]].copy_(value)
        elif key == "policy_head.bias" and value.shape[0] <= target.shape[0]:
            target[: value.shape[0]].copy_(value)
            target[value.shape[0] :] = -2.0
        else:
            missing.append(key)
    policy.load_state_dict(current)
    if missing:
        print(f"policy warm-start: kept initialization for {sorted(missing)}")
    policy.eval()
    return policy, norm_stats, MACRO_ACTIONS
