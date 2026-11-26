"""Evaluation entry point. The scorer instantiates `DoomAgent` from this file.

Contract: docs/CONTRACT.md §6. Self-contained by design: it imports only `numpy`,
`torch`, stdlib and `submission/model.py`, which owns the inference architecture,
the macro-action table and the observation normaliser. Weights are the same
`policy.pt` checkpoint that training writes, so there is one model definition.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

SUBMISSION_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = SUBMISSION_DIR / "weights" / "policy.pt"


def _resolve_device(requested: str) -> torch.device:
    """Accept cuda / cuda:N / cpu / auto and never crash on a CUDA-less host."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        req = "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        device = torch.device(req)
        torch.zeros(1, device=device)  # validates the index and the runtime
        return device
    except Exception:
        return torch.device("cpu")

# Button-edge guard from docs/CONTRACT.md §3: pressing USE again while a door is
# still moving reverses it, so after a press we keep the button released for a few
# decisions. This is an actuator guard, not a decision rule.
USE_COOLDOWN_STEPS = 6
USE_BUTTON = 7


def _load_model_module():
    """Import the sibling `model.py` without depending on sys.path layout."""
    spec = importlib.util.spec_from_file_location("submission_model", SUBMISSION_DIR / "model.py")
    if spec is None or spec.loader is None:  # pragma: no cover - packaging error
        raise ImportError("submission/model.py is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        """Called once. Loads the policy checkpoint and warms it up."""
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = _resolve_device(device)
        if self.device.type == "cuda":
            # Fixed observation shapes every step: let cuDNN pick the fast kernels.
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.set_num_threads(1)

        weights = Path(os.environ.get("DOOM_AGENT_WEIGHTS", DEFAULT_WEIGHTS))
        model = _load_model_module()
        self.policy, self.norm_stats, self.macro = model.load_policy(weights, device=self.device)

        self._state = None
        self._use_cooldown = 0
        self.reset()
        self._warm_up()

    def reset(self) -> None:
        """Called before every map: clear recurrent state and button latches."""
        self._state = self.policy.init_hidden(1, device=self.device)
        self._prev_buttons = np.zeros(9, dtype=np.float32)
        self._use_cooldown = 0

    def act(
        self,
        observation: dict,
        *,
        stochastic: bool = True,
        temperature: float = 0.7,
    ) -> np.ndarray:
        """Return a MultiBinary(9) action derived from the trained policy."""
        buttons, self._state = self.policy.act_obs(
            observation,
            self._state,
            norm_stats=self.norm_stats,
            deterministic=not stochastic,
            prev_buttons=self._prev_buttons,
            temperature=temperature,
        )
        action = np.asarray(buttons, dtype=np.int8).copy()
        if self._use_cooldown > 0:
            action[USE_BUTTON] = 0
            self._use_cooldown -= 1
        elif action[USE_BUTTON]:
            self._use_cooldown = USE_COOLDOWN_STEPS
        self._prev_buttons = action.astype(np.float32)
        return action

    # ------------------------------------------------------------------ helpers
    def _warm_up(self) -> None:
        """One dummy decision so the first scored `act()` is not the slow path."""
        dummy = {
            "rgb": np.zeros((120, 160, 3), np.uint8),
            "depth": np.zeros((120, 160), np.uint8),
            "rays": {
                "distance": np.zeros(64, np.float32),
                "hit_type": np.zeros(64, np.int64),
            },
            "vitals": np.zeros(17, np.float32),
            "visible_entities": {
                "features": np.zeros((32, 5), np.float32),
                "entity_type": np.zeros(32, np.int64),
                "mask": np.zeros(32, np.int8),
            },
        }
        self.act(dummy)
        self.reset()
