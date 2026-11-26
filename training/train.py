"""Training CLI entry point for DOOM RL (Phase 1 plumbing -> Phase 2/3 PPO).

Cross-platform (Windows/macOS/Linux): uses ``pathlib``, ``spawn`` subprocess
workers, and runtime device detection (no unconditional CUDA).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.doomrl.reward import (
    RewardConfig,
    ShapedDoomEnv,
    SyntheticDoomEnv,
    make_shaped_doom_env,
)
from training.doomrl.vec import make_vec_env

TICKS_PER_STEP = 4
DEFAULT_MAP = REPO_ROOT / "maps" / "two_rooms.wad"
DEFAULT_RUN_DIR = REPO_ROOT / "training" / "runs"

__all__ = [
    "ShapedDoomEnv",
    "SyntheticDoomEnv",
    "TrainConfig",
    "build_parser",
    "discover_maps",
    "main",
    "resolve_device",
    "run_phase1_rollout",
]


@dataclass(slots=True)
class TrainConfig:
    """Configuration for training and Phase 1 rollout plumbing."""

    map_path: Path = DEFAULT_MAP
    map_name: str = "MAP01"
    map_dir: Path | None = None
    num_envs: int = 8
    total_steps: int = 1024
    episode_ticks: int = 2100
    seed: int = 0
    device: str = "auto"
    run_dir: Path = DEFAULT_RUN_DIR
    run_name: str | None = None
    render_buffers: bool = False
    dummy_vec: bool = False
    dry_run: bool = False
    log_interval: int = 256


def resolve_device(requested: str = "auto") -> str:
    """Select ``cuda`` or ``cpu`` safely without assuming CUDA availability."""
    req = requested.lower()
    if req not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', or 'cuda'")
    if req == "cpu":
        return "cpu"

    has_cuda = False
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False

    if req == "cuda" and not has_cuda:
        raise RuntimeError("CUDA requested via --device cuda, but no CUDA device is available")
    return "cuda" if has_cuda else "cpu"


def discover_maps(map_path: Path, map_dir: Path | None) -> list[Path]:
    """Resolve training WAD files from ``--map-dir`` or fallback single ``--map``."""
    if map_dir is not None:
        resolved_dir = map_dir if map_dir.is_absolute() else (REPO_ROOT / map_dir)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Map directory not found: {resolved_dir}")
        wads = sorted(resolved_dir.rglob("*.wad"))
        if not wads:
            raise FileNotFoundError(f"No .wad files found under {resolved_dir}")
        return wads

    resolved_map = map_path if map_path.is_absolute() else (REPO_ROOT / map_path)
    if not resolved_map.is_file():
        raise FileNotFoundError(f"Map file not found: {resolved_map}")
    return [resolved_map]


def run_phase1_rollout(
    config: TrainConfig,
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Run Phase 1 vectorized rollout + reward shaping smoke loop and log metrics."""
    device = resolve_device(config.device)
    reward_cfg = reward_config or RewardConfig()
    maps = [config.map_path] if config.dry_run else discover_maps(config.map_path, config.map_dir)

    run_name = config.run_name or time.strftime("phase1_%Y%m%d_%H%M%S")
    out_dir = (
        config.run_dir if config.run_dir.is_absolute() else (REPO_ROOT / config.run_dir)
    ) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    env_fns = [
        partial(
            make_shaped_doom_env,
            wad_path=str(maps[i % len(maps)]),
            map_name=config.map_name,
            episode_ticks=config.episode_ticks,
            render_buffers=config.render_buffers,
            dry_run=config.dry_run,
            reward_config=reward_cfg,
        )
        for i in range(config.num_envs)
    ]

    rng = np.random.default_rng(config.seed)
    vec = make_vec_env(env_fns, subprocess=not config.dummy_vec)
    start_time = time.perf_counter()

    ep_returns = np.zeros(config.num_envs, dtype=np.float64)
    ep_lengths = np.zeros(config.num_envs, dtype=np.int64)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    exits = 0
    total_env_steps = 0

    try:
        vec.reset(seed=config.seed)
        num_iters = max(1, (config.total_steps + config.num_envs - 1) // config.num_envs)
        with metrics_path.open("w", encoding="utf-8") as log_f:
            for step_idx in range(1, num_iters + 1):
                actions = rng.integers(0, 2, size=(config.num_envs, 9), dtype=np.int8)
                _, rewards, terms, truncs, infos = vec.step(actions)
                ep_returns += rewards
                ep_lengths += 1
                total_env_steps += config.num_envs

                for i in range(config.num_envs):
                    if terms[i] or truncs[i]:
                        completed_returns.append(float(ep_returns[i]))
                        completed_lengths.append(int(ep_lengths[i]))
                        final_info = infos[i].get("final_info", infos[i])
                        if final_info.get("exit_reached"):
                            exits += 1
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0

                if total_env_steps % config.log_interval < config.num_envs or step_idx == num_iters:
                    elapsed = max(1e-6, time.perf_counter() - start_time)
                    rec = {
                        "steps": total_env_steps,
                        "episodes": len(completed_returns),
                        "exits": exits,
                        "mean_return": float(np.mean(completed_returns)) if completed_returns else 0.0,
                        "mean_length": float(np.mean(completed_lengths)) if completed_lengths else 0.0,
                        "sps": round(total_env_steps / elapsed, 1),
                        "device": device,
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
    finally:
        vec.close()

    elapsed = max(1e-6, time.perf_counter() - start_time)
    return {
        "device": device,
        "num_envs": config.num_envs,
        "total_steps": total_env_steps,
        "episodes_completed": len(completed_returns),
        "exits": exits,
        "mean_return": float(np.mean(completed_returns)) if completed_returns else 0.0,
        "sps": round(total_env_steps / elapsed, 1),
        "metrics_path": str(metrics_path),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DOOM RL training CLI (Phase 1 plumbing)")
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP, help="Path to training .wad file")
    parser.add_argument("--map-name", default="MAP01", help="Map lump name inside the WAD")
    parser.add_argument("--map-dir", type=Path, default=None, help="Directory of .wad maps to cycle across envs")
    parser.add_argument("--num-envs", type=int, default=8, help="Number of vectorized environments")
    parser.add_argument("--total-steps", type=int, default=1024, help="Total environment steps to execute")
    parser.add_argument("--episode-ticks", type=int, default=2100, help="ViZDoom tick cap per episode")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Output directory for logs")
    parser.add_argument("--run-name", default=None, help="Optional run subdirectory name")
    parser.add_argument(
        "--render-buffers",
        action="store_true",
        default=False,
        help="Enable RGB/depth rendering in doom_env (disabled by default for speed)",
    )
    parser.add_argument(
        "--dummy-vec",
        action="store_true",
        default=False,
        help="Use in-process DummyVecEnv instead of spawn SubprocessVecEnv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run with synthetic contract-matching envs (does not require doom_env/vizdoom)",
    )
    parser.add_argument("--log-interval", type=int, default=256, help="Steps between metric log entries")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        map_path=args.map,
        map_name=args.map_name,
        map_dir=args.map_dir,
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        episode_ticks=args.episode_ticks,
        seed=args.seed,
        device=args.device,
        run_dir=args.run_dir,
        run_name=args.run_name,
        render_buffers=args.render_buffers,
        dummy_vec=args.dummy_vec,
        dry_run=args.dry_run,
        log_interval=args.log_interval,
    )
    summary = run_phase1_rollout(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
