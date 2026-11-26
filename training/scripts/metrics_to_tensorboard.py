"""Convert a training run's metrics.jsonl into TensorBoard event files.

Usage:
    uv run --with tensorboard python training/scripts/metrics_to_tensorboard.py \
        --run training/runs/run_balanced_30m_v2
    uv run --with tensorboard tensorboard --logdir training/runs/run_balanced_30m_v2/tb --port 6006
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

SCALARS = (
    "mean_return",
    "mean_length",
    "sps",
    "entropy",
    "policy_loss",
    "value_loss",
    "approx_kl",
    "clipfrac",
    "explained_variance",
    "lr",
    "intrinsic_reward_mean",
    "intrinsic_return_mean",
    "moved_fraction",
    "exit_share",
    "intrinsic_share",
    "curriculum_exit_rate",
    "curriculum_promotions",
    "curriculum_stage_steps",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run directory containing metrics.jsonl")
    parser.add_argument("--out", default=None, help="output directory (default: <run>/tb)")
    parser.add_argument("--clean", action="store_true", help="remove the output directory first")
    args = parser.parse_args()

    run_dir = Path(args.run)
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise SystemExit(f"missing {metrics_path}")
    out_dir = Path(args.out) if args.out else run_dir / "tb"
    if args.clean:
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(out_dir))
    records = 0
    with metrics_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = int(rec.get("steps", records))
            for key in SCALARS:
                value = rec.get(key)
                if isinstance(value, (int, float)):
                    writer.add_scalar(f"train/{key}", float(value), step)
            for key, value in rec.items():
                if key.startswith("reward_") and isinstance(value, (int, float)):
                    name = key[len("reward_") :].removesuffix("_return_mean")
                    writer.add_scalar(f"reward/{name}", float(value), step)
            stage = rec.get("curriculum_stage")
            if stage is not None:
                writer.add_text("curriculum/stage", str(stage), step)
            records += 1
    writer.close()
    print(f"wrote {records} records to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
