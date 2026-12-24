"""Export a trained policy checkpoint into `submission/weights/policy.pt`.

Writes the same payload shape that training checkpoints use (`model_state_dict`,
`model_config`, `obs_norm_stats`), so `submission/model.py::load_policy` reads it
directly. No architecture is duplicated in the submission and no serialisation
format is involved beyond `torch.save`.

Usage:
    uv run python -m training.export --checkpoint training/runs/ppo/best.pt
    uv run python -m training.export --init          # wiring test, random weights
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from training.doomrl.models import MACRO_ACTIONS, DoomActorCritic
from training.doomrl.obs import OBS_NORM_STATS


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
    """Write `policy.pt` and return its path."""
    torch.manual_seed(seed)
    model = DoomActorCritic(use_depth=use_depth, hidden_dim=hidden_dim)
    if checkpoint is not None:
        model.load_state_dict(_load_state_dict(Path(checkpoint)))

    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "use_depth": use_depth,
            "hidden_dim": hidden_dim,
            "num_actions": int(MACRO_ACTIONS.shape[0]),
        },
        "obs_norm_stats": OBS_NORM_STATS,
        "trained": checkpoint is not None,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "policy.pt"
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="training checkpoint (state_dict or {'model_state_dict': ...})")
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
    print(f"exported {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
