"""Observation tensorisation and fixed normalisation for DoomEnv observations.

Converts raw numpy observation dicts (matching docs/CONTRACT.md) into normalised
PyTorch tensors with an explicit leading batch dimension. Fixed constants here are
exported/duplicated into `submission/model.py` so training and evaluation stay identical.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

NUM_RAYS = 64
NUM_RAY_HIT_TYPES = 6
MAX_ENTITIES = 32
ENTITY_FEATURE_DIM = 5
NUM_ENTITY_TYPES = 12
VITALS_DIM = 17
DEPTH_SHAPE = (120, 160)

# Fixed per-field scales matching VITALS_FIELDS in env/doom_env/spaces.py:
#   health(0-200), armor(0-200), selected_weapon(0-7), selected_weapon_ammo,
#   ammo_bullets, ammo_shells, ammo_rockets, ammo_cells,
#   6 key flags (0/1), vel_forward, vel_right, vel_up (units/tic).
VITALS_SCALE = np.array(
    [
        100.0,  # health
        100.0,  # armor
        7.0,    # selected_weapon
        50.0,   # selected_weapon_ammo
        100.0,  # ammo_bullets
        50.0,   # ammo_shells
        25.0,   # ammo_rockets
        100.0,  # ammo_cells
        1.0,    # key_blue_card
        1.0,    # key_yellow_card
        1.0,    # key_red_card
        1.0,    # key_blue_skull
        1.0,    # key_yellow_skull
        1.0,    # key_red_skull
        20.0,   # vel_forward
        20.0,   # vel_right
        20.0,   # vel_up
    ],
    dtype=np.float32,
)

# Entity features: [dist/1024, sin_rel_angle, cos_rel_angle, rel_vel_fwd, rel_vel_right]
ENTITY_SCALE = np.array([1.0, 1.0, 1.0, 20.0, 20.0], dtype=np.float32)

OBS_NORM_STATS = {
    "vitals_scale": VITALS_SCALE.tolist(),
    "entity_scale": ENTITY_SCALE.tolist(),
    "depth_scale": 255.0,
    "clip_range": 10.0,
}

_CLIP = 10.0


def _to_tensor(arr: Any, dtype: torch.dtype, device: torch.device | str | None) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(arr), dtype=dtype, device=device)


def encode_obs(
    obs: dict[str, Any],
    device: torch.device | str | None = None,
    *,
    include_depth: bool = False,
) -> dict[str, torch.Tensor]:
    """Encode a single observation dict or batched dict into normalised tensors.

    Single observations (unbatched, e.g. vitals shape (17,)) are promoted to batch size 1.
    Returns:
        rays:            float32 (B, 7, 64)  [distance, 6-way one-hot hit_type]
        vitals:          float32 (B, 17)
        entity_features: float32 (B, 32, 5)
        entity_type:     int64   (B, 32)
        entity_mask:     bool    (B, 32)
        depth:           float32 (B, 1, 120, 160)  [only when include_depth=True]
    """
    vitals_raw = _to_tensor(obs["vitals"], torch.float32, device)
    unbatched = vitals_raw.ndim == 1
    if unbatched:
        vitals_raw = vitals_raw.unsqueeze(0)

    vitals_scale = torch.as_tensor(VITALS_SCALE, dtype=torch.float32, device=vitals_raw.device)
    vitals = torch.clamp(vitals_raw / vitals_scale, -_CLIP, _CLIP)

    rays_dict = obs["rays"]
    ray_dist = _to_tensor(rays_dict["distance"], torch.float32, vitals.device)
    ray_type = _to_tensor(rays_dict["hit_type"], torch.int64, vitals.device)
    if unbatched:
        ray_dist = ray_dist.unsqueeze(0)
        ray_type = ray_type.unsqueeze(0)
    ray_dist = torch.clamp(ray_dist, 0.0, 1.0).unsqueeze(1)  # (B, 1, 64)
    ray_type = torch.clamp(ray_type, 0, NUM_RAY_HIT_TYPES - 1)
    ray_onehot = F.one_hot(ray_type, num_classes=NUM_RAY_HIT_TYPES).permute(0, 2, 1).to(torch.float32)
    rays = torch.cat([ray_dist, ray_onehot], dim=1)  # (B, 7, 64)

    ent_dict = obs["visible_entities"]
    ent_feat = _to_tensor(ent_dict["features"], torch.float32, vitals.device)
    ent_type = _to_tensor(ent_dict["entity_type"], torch.int64, vitals.device)
    ent_mask = _to_tensor(ent_dict["mask"], torch.bool, vitals.device)
    if unbatched:
        ent_feat = ent_feat.unsqueeze(0)
        ent_type = ent_type.unsqueeze(0)
        ent_mask = ent_mask.unsqueeze(0)

    ent_scale = torch.as_tensor(ENTITY_SCALE, dtype=torch.float32, device=vitals.device)
    ent_feat = torch.clamp(ent_feat / ent_scale, -_CLIP, _CLIP)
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
            depth = depth.unsqueeze(1)  # (B, 1, H, W)
        out["depth"] = torch.clamp(depth / 255.0, 0.0, 1.0)

    return out


def encode_batch(
    obs_list: Sequence[dict[str, Any]],
    device: torch.device | str | None = None,
    *,
    include_depth: bool = False,
) -> dict[str, torch.Tensor]:
    """Collate and encode a sequence of single observation dicts into a batch."""
    if not obs_list:
        raise ValueError("obs_list must be non-empty")
    batched: dict[str, Any] = {
        "vitals": np.stack([o["vitals"] for o in obs_list], axis=0),
        "rays": {
            "distance": np.stack([o["rays"]["distance"] for o in obs_list], axis=0),
            "hit_type": np.stack([o["rays"]["hit_type"] for o in obs_list], axis=0),
        },
        "visible_entities": {
            "features": np.stack([o["visible_entities"]["features"] for o in obs_list], axis=0),
            "entity_type": np.stack([o["visible_entities"]["entity_type"] for o in obs_list], axis=0),
            "mask": np.stack([o["visible_entities"]["mask"] for o in obs_list], axis=0),
        },
    }
    if include_depth:
        batched["depth"] = np.stack([o["depth"] for o in obs_list], axis=0)
    return encode_obs(batched, device=device, include_depth=include_depth)


RND_FEATURE_DIM = (1 + NUM_RAY_HIT_TYPES) * NUM_RAYS + VITALS_DIM  # 7 * 64 + 17 = 465


def flatten_rnd_features(enc_obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten normalised rays and vitals into a (..., 465) vector for RND."""
    rays = enc_obs["rays"]
    vitals = enc_obs["vitals"]
    prefix = vitals.shape[:-1]
    return torch.cat([rays.reshape(*prefix, -1), vitals], dim=-1)


def export_norm_stats(path: str | Path, stats: dict[str, Any] | None = None) -> Path:
    """Write fixed observation normalisation constants as JSON alongside weights."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = OBS_NORM_STATS if stats is None else stats
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_norm_stats(path: str | Path) -> dict[str, Any]:
    """Read exported observation normalisation constants from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
