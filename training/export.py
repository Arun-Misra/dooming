"""Export a trained policy to `submission/weights/` as TorchScript + metadata.

The exported module takes plain tensors (no dict inputs) so `submission/agent.py`
needs no architecture code and stays self-contained: only `torch`, `numpy` and
files under `submission/` are imported at evaluation time.

Usage:
    uv run python -m training.export --checkpoint training/runs/ppo/best.pt
    uv run python -m training.export --init          # wiring test, random weights
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.doomrl.models import (
    MACRO_ACTIONS,
    SPATIAL_MEM_CHANNELS,
    SPATIAL_MEM_GRID,
    DoomActorCritic,
)
from training.doomrl.obs import (
    ENTITY_SCALE,
    NUM_RAYS,
    NUM_RAY_HIT_TYPES,
    OBS_NORM_STATS,
    VITALS_SCALE,
)

NUM_ENTITY_TYPES = 12
ENTITY_FEATURE_DIM = 5
VITALS_DIM = 17


class InferenceWrapper(torch.nn.Module):
    """Tensor-in / tensor-out view of `DoomActorCritic` (traced for evaluation)."""

    def __init__(self, model: DoomActorCritic):
        super().__init__()
        self.model = model

    def forward(
        self,
        rays: torch.Tensor,
        vitals: torch.Tensor,
        entity_features: torch.Tensor,
        entity_type: torch.Tensor,
        entity_mask: torch.Tensor,
        gru: torch.Tensor,
        spatial: torch.Tensor,
    ):
        obs = {
            "rays": rays,
            "vitals": vitals,
            "entity_features": entity_features,
            "entity_type": entity_type,
            "entity_mask": entity_mask,
        }
        logits, value, state = self.model(obs, (gru, spatial))
        return logits, value, state.gru, state.spatial


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict):
        for key in ("model_state_dict", "state_dict", "model", "policy"):
            if key in blob and isinstance(blob[key], dict):
                blob = blob[key]
                break
    if not isinstance(blob, dict):
        raise ValueError(f"{path} does not contain a state dict")
    return blob


def export_policy(
    out_dir: str | Path = "submission/weights",
    *,
    checkpoint: str | Path | None = None,
    hidden_dim: int = 256,
    use_depth: bool = False,
    seed: int = 0,
) -> Path:
    """Write `policy.pt` (TorchScript) and `meta.json`; return the weights path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model = DoomActorCritic(use_depth=use_depth, hidden_dim=hidden_dim)
    if checkpoint is not None:
        model.load_state_dict(_load_state_dict(Path(checkpoint)))
    model.eval()

    wrapper = InferenceWrapper(model).eval()
    example = (
        torch.zeros(1, 1 + NUM_RAY_HIT_TYPES, NUM_RAYS),
        torch.zeros(1, VITALS_DIM),
        torch.zeros(1, 32, ENTITY_FEATURE_DIM),
        torch.zeros(1, 32, dtype=torch.int64),
        torch.zeros(1, 32, dtype=torch.bool),
        torch.zeros(1, 1, hidden_dim),
        torch.zeros(1, SPATIAL_MEM_CHANNELS, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID),
    )
    with torch.no_grad():
        scripted = torch.jit.trace(wrapper, example)

    weights_path = out_dir / "policy.pt"
    torch.jit.save(scripted, str(weights_path))

    meta = {
        "format": "torchscript",
        "hidden_dim": hidden_dim,
        "use_depth": use_depth,
        "num_actions": int(MACRO_ACTIONS.shape[0]),
        "macro_actions": np.asarray(MACRO_ACTIONS, dtype=np.int8).tolist(),
        "num_rays": NUM_RAYS,
        "num_ray_hit_types": NUM_RAY_HIT_TYPES,
        "num_entity_types": NUM_ENTITY_TYPES,
        "spatial_channels": SPATIAL_MEM_CHANNELS,
        "spatial_grid": SPATIAL_MEM_GRID,
        "norm": OBS_NORM_STATS,
        "source_checkpoint": None if checkpoint is None else str(checkpoint),
        "trained": checkpoint is not None,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="training checkpoint (state_dict or {'model': ...})")
    parser.add_argument("--init", action="store_true", help="export randomly initialised weights")
    parser.add_argument("--out-dir", default="submission/weights")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--use-depth", action="store_true")
    args = parser.parse_args(argv)

    if not args.checkpoint and not args.init:
        parser.error("pass --checkpoint PATH or --init")

    path = export_policy(
        args.out_dir,
        checkpoint=args.checkpoint,
        hidden_dim=args.hidden_dim,
        use_depth=args.use_depth,
    )
    print(f"exported {path} ({path.stat().st_size / 1e6:.2f} MB) and meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
