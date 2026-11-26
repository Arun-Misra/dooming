"""Evaluation entry point. The scorer instantiates `DoomAgent` from this file.

Contract: docs/CONTRACT.md §6. Self-contained by design: it imports only `numpy`,
`torch` and files inside `submission/`. The network is a TorchScript archive
exported by `training/export.py`, so no training code or `doom_env` is needed here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

SUBMISSION_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_DIR = SUBMISSION_DIR / "weights"

# Button-edge guard from docs/CONTRACT.md §3: pressing USE again while a door is
# still moving reverses it, so after a press we keep the button released for a few
# decisions. This is an actuator guard, not a decision rule.
USE_COOLDOWN_STEPS = 6

RAY_HIT_TYPES = 6
MAX_ENTITIES = 32
ENTITY_FEATURE_DIM = 5
NUM_ENTITY_TYPES = 12


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        """Called once. Loads the TorchScript policy and warms it up."""
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device)
        torch.set_num_threads(1)

        weights_dir = Path(os.environ.get("DOOM_AGENT_WEIGHTS_DIR", DEFAULT_WEIGHTS_DIR))
        meta = json.loads((weights_dir / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.module = torch.jit.load(str(weights_dir / "policy.pt"), map_location=self.device).eval()

        self.macro = np.asarray(meta["macro_actions"], dtype=np.int8)
        self.vitals_scale = np.asarray(meta["norm"]["vitals_scale"], dtype=np.float32)
        self.entity_scale = np.asarray(meta["norm"]["entity_scale"], dtype=np.float32)
        self.clip = float(meta["norm"]["clip_range"])
        self.hidden_dim = int(meta["hidden_dim"])
        self.spatial_channels = int(meta["spatial_channels"])
        self.spatial_grid = int(meta["spatial_grid"])

        self._gru = None
        self._spatial = None
        self._use_cooldown = 0
        self.reset()
        self._warm_up()

    def reset(self) -> None:
        """Called before every map: clear recurrent state and button latches."""
        self._gru = torch.zeros(1, 1, self.hidden_dim, device=self.device)
        self._spatial = torch.zeros(
            1, self.spatial_channels, self.spatial_grid, self.spatial_grid, device=self.device
        )
        self._use_cooldown = 0

    def act(self, observation: dict) -> np.ndarray:
        """Return a MultiBinary(9) action derived from the trained policy."""
        rays = self._rays(observation["rays"])
        vitals = self._vitals(observation["vitals"])
        features, entity_type, mask = self._entities(observation["visible_entities"])

        with torch.no_grad():
            logits, _, self._gru, self._spatial = self.module(
                rays, vitals, features, entity_type, mask, self._gru, self._spatial
            )

        action = self.macro[int(torch.argmax(logits, dim=-1).item())].copy()
        if self._use_cooldown > 0:
            action[7] = 0
            self._use_cooldown -= 1
        elif action[7]:
            self._use_cooldown = USE_COOLDOWN_STEPS
        return action

    # ------------------------------------------------------------------ helpers
    def _warm_up(self) -> None:
        zeros = (
            torch.zeros(1, 1 + RAY_HIT_TYPES, int(self.meta["num_rays"]), device=self.device),
            torch.zeros(1, self.vitals_scale.size, device=self.device),
            torch.zeros(1, MAX_ENTITIES, ENTITY_FEATURE_DIM, device=self.device),
            torch.zeros(1, MAX_ENTITIES, dtype=torch.int64, device=self.device),
            torch.zeros(1, MAX_ENTITIES, dtype=torch.bool, device=self.device),
            torch.zeros(1, 1, self.hidden_dim, device=self.device),
            torch.zeros(
                1, self.spatial_channels, self.spatial_grid, self.spatial_grid, device=self.device
            ),
        )
        with torch.no_grad():
            self.module(*zeros)

    def _rays(self, rays: dict) -> torch.Tensor:
        distance = np.clip(np.asarray(rays["distance"], np.float32), 0.0, 1.0)[None, None, :]
        hit_type = np.clip(np.asarray(rays["hit_type"], np.int64), 0, RAY_HIT_TYPES - 1)
        one_hot = np.eye(RAY_HIT_TYPES, dtype=np.float32)[hit_type].T[None, :, :]
        return torch.from_numpy(np.concatenate([distance, one_hot], axis=1)).to(self.device)

    def _vitals(self, vitals: np.ndarray) -> torch.Tensor:
        scaled = np.clip(np.asarray(vitals, np.float32) / self.vitals_scale, -self.clip, self.clip)
        return torch.from_numpy(scaled[None, :]).to(self.device)

    def _entities(self, entities: dict):
        features = np.clip(np.asarray(entities["features"], np.float32) / self.entity_scale,
                           -self.clip, self.clip)
        mask = np.asarray(entities["mask"]).astype(bool)
        features = features * mask[..., None]
        entity_type = np.clip(np.asarray(entities["entity_type"], np.int64), 0, NUM_ENTITY_TYPES - 1) * mask
        return (
            torch.from_numpy(features[None]).to(self.device),
            torch.from_numpy(entity_type[None]).to(self.device),
            torch.from_numpy(mask[None]).to(self.device),
        )
