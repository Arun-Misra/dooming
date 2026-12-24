"""Training CLI entry point for DOOM RL (Phase 1 rollout -> Phase 2 PPO -> Phase 3 curriculum/curiosity).

Cross-platform (Windows/macOS/Linux): uses ``pathlib``, ``spawn`` subprocess
workers, and runtime device detection (no unconditional CUDA).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows/macOS spawn re-imports this module in every env worker. Keep the
# worker import light: torch and the training-only modules are only needed in
# the parent. Loading torch in 20 workers exhausts the paging file.
if __name__ != "__mp_main__":
    import torch

    from training.doomrl.intrinsic import IntrinsicConfig, IntrinsicCuriosity
    from training.doomrl.models import DoomActorCritic
    from training.doomrl.ppo import (
        PPOConfig,
        RecurrentPPO,
        RolloutBuffer,
        load_checkpoint,
        save_checkpoint,
    )

from training.doomrl.curriculum import (
    STAGES,
    CurriculumConfig,
    CurriculumManager,
    StageGate,
    scaled_stage_gates,
)
from training.doomrl.reward import (
    MultiMapDoomEnv,
    RewardConfig,
    ShapedDoomEnv,
    SyntheticDoomEnv,
    make_shaped_doom_env,
)
from training.doomrl.vec import make_vec_env
from training.mapgen.batch import generate_batch, verify_manifest
from training.mapgen.layout import TIERS, generate_layout
from training.mapgen.wad import write_wad

TICKS_PER_STEP = 4
DEFAULT_MAP = REPO_ROOT / "maps" / "two_rooms.wad"
DEFAULT_RUN_DIR = REPO_ROOT / "training" / "runs"
DEFAULT_MAP_OUT_DIR = REPO_ROOT / "training" / "maps"

__all__ = [
    "HYPERPARAM_PRESETS",
    "MultiMapDoomEnv",
    "ShapedDoomEnv",
    "SyntheticDoomEnv",
    "TrainConfig",
    "build_parser",
    "discover_maps",
    "discover_tier_pools",
    "generate_training_maps",
    "get_preset",
    "main",
    "resolve_device",
    "run_hyperparam_sweep",
    "run_phase1_rollout",
    "run_ppo_training",
]


HYPERPARAM_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "ppo": {"rollout_steps": 128, "num_minibatches": 4, "chunk_len": 32, "update_epochs": 4, "lr": 3e-4, "ent_coef": 0.005, "clip_coef": 0.2, "vf_coef": 0.5, "gamma": 0.995, "gae_lambda": 0.98},
        "intrinsic": {"int_coef": 0.02, "int_coef_final": 0.005, "rnd_weight": 0.5, "forward_weight": 0.5},
        "reward": {},
        "replay_mix": 0.25,
    },
    "high_explore": {
        "ppo": {"rollout_steps": 128, "num_minibatches": 4, "chunk_len": 32, "update_epochs": 4, "lr": 2.5e-4, "ent_coef": 0.01, "clip_coef": 0.2, "vf_coef": 0.5, "gamma": 0.995, "gae_lambda": 0.98},
        "intrinsic": {"int_coef": 0.03, "int_coef_final": 0.008, "rnd_weight": 0.6, "forward_weight": 0.4},
        "reward": {"exploration_reward": 0.06, "key_reward": 3.5, "locked_door_reward": 3.0},
        "replay_mix": 0.30,
    },
    "combat_focus": {
        "ppo": {"rollout_steps": 128, "num_minibatches": 4, "chunk_len": 32, "update_epochs": 4, "lr": 3e-4, "ent_coef": 0.005, "clip_coef": 0.15, "vf_coef": 0.5, "gamma": 0.995, "gae_lambda": 0.98},
        "intrinsic": {"int_coef": 0.01, "int_coef_final": 0.003, "rnd_weight": 0.4, "forward_weight": 0.6},
        "reward": {"kill_reward": 2.5, "damage_taken_scale": -0.03},
        "replay_mix": 0.25,
    },
    "fast_smoke": {
        "ppo": {"rollout_steps": 32, "num_minibatches": 2, "chunk_len": 16, "update_epochs": 2, "lr": 3e-4, "ent_coef": 0.005, "clip_coef": 0.2, "vf_coef": 0.5, "gamma": 0.995, "gae_lambda": 0.98},
        "intrinsic": {"int_coef": 0.02, "int_coef_final": 0.005, "rnd_weight": 0.5, "forward_weight": 0.5},
        "reward": {},
        "replay_mix": 0.25,
    },
}


def get_preset(name: str) -> dict[str, Any]:
    """Return fresh ``PPOConfig``, ``IntrinsicConfig``, ``RewardConfig``, and ``replay_mix`` for ``name``."""
    if name not in HYPERPARAM_PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(HYPERPARAM_PRESETS)}")
    spec = HYPERPARAM_PRESETS[name]
    return {
        "ppo_config": PPOConfig(**spec["ppo"]),
        "intrinsic_config": IntrinsicConfig(**spec["intrinsic"]),
        "reward_config": RewardConfig(**spec["reward"]),
        "replay_mix": float(spec["replay_mix"]),
    }


@dataclass(slots=True)
class TrainConfig:
    """Configuration for rollout plumbing, recurrent PPO, curriculum, and curiosity."""

    mode: str = "ppo"
    map_path: Path = DEFAULT_MAP
    map_name: str = "MAP01"
    map_dir: Path | None = None
    tiers: tuple[str, ...] = ()
    num_maps: int = 16
    maps_per_tier: int = 20
    num_envs: int = 8
    total_steps: int = 50_000
    episode_ticks: int = 2100
    seed: int = 0
    device: str = "auto"
    run_dir: Path = DEFAULT_RUN_DIR
    run_name: str | None = None
    render_buffers: bool = False
    use_depth: bool = False
    dummy_vec: bool = False
    dry_run: bool = False
    log_interval: int = 256
    save_interval: int = 10
    resume: Path | None = None
    curriculum: bool = False
    replay_mix: float = 0.25
    start_stage: int = 0
    curiosity: bool = False
    freeze_backbone: bool = False


def resolve_device(requested: str = "auto") -> str:
    """Select ``cuda`` or ``cpu`` safely, verifying kernel compatibility on ``auto``."""
    req = requested.lower()
    if req not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', or 'cuda'")
    if req == "cpu":
        return "cpu"

    has_cuda = bool(torch.cuda.is_available())
    if not has_cuda:
        if req == "cuda":
            raise RuntimeError("CUDA requested via --device cuda, but no CUDA device is available")
        return "cpu"

    try:
        probe = torch.nn.GRU(4, 4).to("cuda")
        probe(torch.zeros(1, 1, 4, device="cuda"))
        # GPU fast paths: fixed shapes every step, and TF32 is plenty for PPO.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return "cuda"
    except Exception as exc:
        if req == "cuda":
            raise RuntimeError(f"CUDA requested via --device cuda, but CUDA probe failed: {exc}") from exc
        warnings.warn(f"CUDA unusable ({exc}); falling back to CPU.", RuntimeWarning, stacklevel=2)
        return "cpu"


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


def generate_training_maps(
    tiers: tuple[str, ...],
    num_maps: int,
    out_dir: Path,
    *,
    seed: int = 0,
    map_name: str = "MAP01",
) -> list[Path]:
    """Generate procedural WADs across ``tiers`` using ``training.mapgen``."""
    if num_maps < 1:
        raise ValueError("num_maps must be >= 1")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx in range(num_maps):
        tier = tiers[idx % len(tiers)]
        map_seed = seed * 10_000 + idx
        layout = generate_layout(tier, seed=map_seed)
        wad_path = out_dir / f"{tier}_{idx:03d}_s{map_seed}.wad"
        write_wad(layout, wad_path, map_name=map_name)
        paths.append(wad_path)
    return paths


def discover_tier_pools(
    config: TrainConfig,
    run_name: str,
) -> dict[str, list[str]]:
    """Load or generate per-tier WAD pools for all 5 curriculum stages."""
    if config.dry_run:
        return {
            tier: [f"synthetic://{tier}/{i:03d}.wad" for i in range(max(2, config.maps_per_tier))]
            for tier in STAGES
        }

    if config.map_dir is not None:
        resolved = config.map_dir if config.map_dir.is_absolute() else (REPO_ROOT / config.map_dir)
        manifest = resolved / "manifest.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if any("sha256" in m for m in data.get("maps", [])):
                ok, errors = verify_manifest(manifest)
                if not ok:
                    raise RuntimeError(f"Frozen manifest verification failed for {manifest}: {errors[:3]}")
            pools: dict[str, list[str]] = {t: [] for t in STAGES}
            for rec in data.get("maps", []):
                tier = rec.get("tier")
                wad_p = Path(rec["wad_path"])
                if not wad_p.is_absolute():
                    wad_p = REPO_ROOT / wad_p
                if tier in pools and wad_p.is_file():
                    pools[tier].append(str(wad_p))
            if all(pools.values()):
                return pools

        pools = {}
        for tier in STAGES:
            tier_dir = resolved / tier
            wads = sorted(tier_dir.glob("*.wad")) if tier_dir.is_dir() else []
            if wads:
                pools[tier] = [str(w) for w in wads]
        if len(pools) == len(STAGES):
            return pools

    out_dir = DEFAULT_MAP_OUT_DIR / f"{run_name}_curriculum"
    records = generate_batch(
        out_dir,
        count=config.maps_per_tier * len(STAGES),
        tiers=STAGES,
        seed_start=config.seed * 10_000,
        split="train",
        map_name=config.map_name,
    )
    pools = {tier: [] for tier in STAGES}
    for rec in records:
        pools[rec.tier].append(str(Path(rec.wad_path).resolve()))
    return pools


def _resolve_maps(config: TrainConfig, run_name: str) -> list[Path]:
    if config.dry_run:
        return [config.map_path]
    if config.tiers:
        return generate_training_maps(
            config.tiers,
            config.num_maps,
            DEFAULT_MAP_OUT_DIR / run_name,
            seed=config.seed,
            map_name=config.map_name,
        )
    return discover_maps(config.map_path, config.map_dir)


def _make_env_fns(
    config: TrainConfig,
    maps: list[Path],
    reward_cfg: RewardConfig,
    *,
    tier_pools: dict[str, list[str]] | None = None,
    curriculum: CurriculumManager | None = None,
) -> list[partial]:
    render_buffers = config.render_buffers or config.use_depth
    if tier_pools is not None and curriculum is not None:
        env_tiers = curriculum.assign_env_tiers(config.num_envs)
        return [
            partial(
                make_shaped_doom_env,
                wad_path=tier_pools[tier][0],
                map_name=config.map_name,
                episode_ticks=config.episode_ticks,
                render_buffers=render_buffers,
                dry_run=config.dry_run,
                reward_config=reward_cfg,
                wad_pool=tier_pools[tier],
                seed=config.seed + i,
            )
            for i, tier in enumerate(env_tiers)
        ]

    return [
        partial(
            make_shaped_doom_env,
            wad_path=str(maps[i % len(maps)]),
            map_name=config.map_name,
            episode_ticks=config.episode_ticks,
            render_buffers=render_buffers,
            dry_run=config.dry_run,
            reward_config=reward_cfg,
            seed=config.seed + i,
        )
        for i in range(config.num_envs)
    ]


def run_phase1_rollout(
    config: TrainConfig,
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Run Phase 1 vectorized rollout + reward shaping smoke loop and log metrics."""
    device = resolve_device(config.device)
    reward_cfg = reward_config or RewardConfig()
    run_name = config.run_name or time.strftime("phase1_%Y%m%d_%H%M%S")
    maps = _resolve_maps(config, run_name)

    out_dir = (
        config.run_dir if config.run_dir.is_absolute() else (REPO_ROOT / config.run_dir)
    ) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    rng = np.random.default_rng(config.seed)
    vec = make_vec_env(_make_env_fns(config, maps, reward_cfg), subprocess=not config.dummy_vec)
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


def run_ppo_training(
    config: TrainConfig,
    ppo_config: PPOConfig | None = None,
    reward_config: RewardConfig | None = None,
    *,
    intrinsic_config: IntrinsicConfig | None = None,
    curriculum_config: CurriculumConfig | None = None,
) -> dict[str, Any]:
    """Train ``DoomActorCritic`` with recurrent PPO, optional curiosity, and curriculum."""
    device = resolve_device(config.device)
    ppo_cfg = ppo_config or PPOConfig()
    reward_cfg = reward_config or RewardConfig()
    run_name = config.run_name or time.strftime("ppo_%Y%m%d_%H%M%S")

    curriculum: CurriculumManager | None = None
    tier_pools: dict[str, list[str]] | None = None
    if config.curriculum:
        curr_cfg = curriculum_config or CurriculumConfig(
            replay_mix_prob=config.replay_mix,
            gates=scaled_stage_gates(config.total_steps, config.num_envs),
        )
        curriculum = CurriculumManager(curr_cfg, start_stage=config.start_stage)
        tier_pools = discover_tier_pools(config, run_name)
        maps: list[Path] = []
    else:
        maps = _resolve_maps(config, run_name)

    curiosity: IntrinsicCuriosity | None = None
    if config.curiosity or intrinsic_config is not None:
        curiosity = IntrinsicCuriosity(intrinsic_config or IntrinsicConfig())

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    out_dir = (
        config.run_dir if config.run_dir.is_absolute() else (REPO_ROOT / config.run_dir)
    ) / run_name
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
                "ppo_config": asdict(ppo_cfg),
                "reward_config": asdict(reward_cfg),
                "intrinsic_config": asdict(curiosity.config) if curiosity is not None else None,
                "curriculum_config": asdict(curriculum.config) if curriculum is not None else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model = DoomActorCritic(use_depth=config.use_depth)
    if config.freeze_backbone:
        for name, param in model.named_parameters():
            if not (name.startswith("policy_head") or name.startswith("value_head")):
                param.requires_grad_(False)
    trainer = RecurrentPPO(model, ppo_cfg, device=device, curiosity=curiosity)
    int_coef_start = curiosity.config.int_coef if curiosity is not None else 0.0
    int_coef_final = curiosity.config.int_coef_final if curiosity is not None else 0.0

    start_step = 0
    start_update = 0
    if config.resume is not None:
        ckpt = load_checkpoint(
            config.resume,
            model,
            trainer.optimizer,
            curiosity=curiosity,
            curiosity_optimizer=trainer.curiosity_optimizer,
            curriculum=curriculum,
            device=device,
        )
        start_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update", 0))

    steps_per_update = ppo_cfg.rollout_steps * config.num_envs
    remaining_steps = max(1, config.total_steps - start_step)
    num_updates = max(1, math.ceil(remaining_steps / steps_per_update))
    total_target_updates = start_update + num_updates

    buffer = RolloutBuffer(
        ppo_cfg.rollout_steps,
        config.num_envs,
        model.hidden_dim,
        use_depth=config.use_depth,
    )
    env_fns = _make_env_fns(
        config,
        maps,
        reward_cfg,
        tier_pools=tier_pools,
        curriculum=curriculum,
    )
    vec = make_vec_env(env_fns, subprocess=not config.dummy_vec)

    start_time = time.perf_counter()
    global_step = start_step
    recent_returns: list[float] = []
    recent_lengths: list[int] = []
    total_episodes = 0
    total_exits = 0
    total_deaths = 0
    # Harder tiers carry more weight in the competition, so a 20% exit rate on
    # gauntlet must beat a 70% exit rate on warmup.
    stage_weights = {
        "warmup": 0.2,
        "combat": 0.5,
        "exploration": 0.8,
        "progression": 1.0,
        "gauntlet": 1.2,
    }
    best_score = (-float("inf"), float("-inf"))
    last_losses: dict[str, float] = {}
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"

    try:
        obs, _ = vec.reset(seed=config.seed)
        hidden = model.init_hidden(config.num_envs, device=device)
        episode_start = torch.ones(config.num_envs, dtype=torch.bool, device=device)

        log_mode = "a" if (config.resume is not None and metrics_path.exists()) else "w"
        with metrics_path.open(log_mode, encoding="utf-8") as log_f:
            for u in range(1, num_updates + 1):
                update_idx = start_update + u
                progress = (update_idx - 1) / max(1, total_target_updates)
                if curiosity is not None:
                    # RMS-normalised novelty never decays on its own; anneal it so
                    # late training optimises exits rather than novelty.
                    curiosity.set_int_coef(
                        int_coef_start + (int_coef_final - int_coef_start) * progress
                    )
                obs, hidden, episode_start, rstats = trainer.collect_rollout(
                    vec, obs, hidden, episode_start, buffer
                )
                global_step += steps_per_update

                last_losses = trainer.update(
                    buffer, obs, hidden, episode_start, progress=progress
                )

                ep_rets = rstats["completed_returns"]
                ep_lens = rstats["completed_lengths"]
                recent_returns.extend(ep_rets)
                recent_lengths.extend(ep_lens)
                if len(recent_returns) > 50:
                    recent_returns = recent_returns[-50:]
                    recent_lengths = recent_lengths[-50:]

                total_episodes += len(ep_rets)
                total_exits += int(rstats["exits"])
                total_deaths += int(rstats["deaths"])

                promoted = False
                if curriculum is not None and tier_pools is not None:
                    promoted = curriculum.record(
                        steps_delta=steps_per_update,
                        episode_returns=ep_rets,
                        exits=int(rstats["exits"]),
                    )
                    if promoted:
                        new_tiers = curriculum.assign_env_tiers(config.num_envs)
                        vec.call_each("set_wad_pool", [(tier_pools[t],) for t in new_tiers])

                mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                mean_len = float(np.mean(recent_lengths)) if recent_lengths else 0.0
                elapsed = max(1e-6, time.perf_counter() - start_time)
                component_returns = rstats.get("component_return_means") or {}
                intrinsic_return_mean = float(rstats.get("intrinsic_return_mean", 0.0))
                total_component = float(component_returns.get("total", 0.0))
                exit_component = float(component_returns.get("exit", 0.0))

                rec: dict[str, Any] = {
                    "update": update_idx,
                    "steps": global_step,
                    "episodes": total_episodes,
                    "exits": total_exits,
                    "deaths": total_deaths,
                    "mean_return": mean_ret,
                    "mean_length": mean_len,
                    "sps": round((global_step - start_step) / elapsed, 1),
                    "intrinsic_reward_mean": round(float(rstats.get("int_reward_mean", 0.0)), 5),
                    "intrinsic_return_mean": round(intrinsic_return_mean, 5),
                    "moved_fraction": round(float(rstats.get("moved_fraction", 0.0)), 4),
                    "attack_frac": round(float(rstats.get("attack_frac", 0.0)), 4),
                    "device": device,
                    **last_losses,
                }
                if abs(total_component) > 1e-6:
                    rec["exit_share"] = round(exit_component / abs(total_component), 4)
                    rec["intrinsic_share"] = round(
                        abs(intrinsic_return_mean)
                        / (abs(total_component) + abs(intrinsic_return_mean)),
                        4,
                    )
                for key, value in component_returns.items():
                    rec[f"reward_{key}_return_mean"] = round(float(value), 4)
                if curriculum is not None:
                    rec["curriculum_stage"] = curriculum.current_stage
                    rec["curriculum_stage_steps"] = curriculum.stage_steps
                    rec["curriculum_exit_rate"] = round(curriculum.rolling_exit_rate, 4)
                    rec["curriculum_promotions"] = curriculum.promotions
                    rec["curriculum_promoted"] = promoted
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()

                should_save = (update_idx % max(1, config.save_interval) == 0) or (u == num_updates)
                if should_save:
                    save_checkpoint(
                        latest_ckpt,
                        model=model,
                        optimizer=trainer.optimizer,
                        global_step=global_step,
                        update=update_idx,
                        ppo_config=ppo_cfg,
                        curiosity=curiosity,
                        curiosity_optimizer=trainer.curiosity_optimizer,
                        curriculum=curriculum,
                        extra={"mean_return": mean_ret, "exits": total_exits},
                    )
                    save_checkpoint(
                        ckpt_dir / f"ckpt_{global_step}.pt",
                        model=model,
                        optimizer=trainer.optimizer,
                        global_step=global_step,
                        update=update_idx,
                        ppo_config=ppo_cfg,
                        curiosity=curiosity,
                        curiosity_optimizer=trainer.curiosity_optimizer,
                        curriculum=curriculum,
                        extra={"mean_return": mean_ret, "exits": total_exits},
                    )
                cur_stage = curriculum.current_stage if curriculum is not None else "warmup"
                cur_stage_idx = curriculum.stage_idx if curriculum is not None else 0
                exit_rate = float(curriculum.rolling_exit_rate) if curriculum is not None else 0.0
                # Weight by tier difficulty: an exit on gauntlet is worth more than
                # one on warmup, and the rolling exit rate resets on promotion.
                # Do not add a free stage bonus: a new stage with 0 exits must not
                # overwrite a warmup policy that actually exits.
                stage_weight = stage_weights.get(cur_stage, 1.0)
                cur_score = (stage_weight * exit_rate, mean_ret)
                if recent_returns and cur_score >= best_score:
                    best_score = cur_score
                    save_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=trainer.optimizer,
                        global_step=global_step,
                        update=update_idx,
                        ppo_config=ppo_cfg,
                        curiosity=curiosity,
                        curiosity_optimizer=trainer.curiosity_optimizer,
                        curriculum=curriculum,
                        extra={"mean_return": mean_ret, "exits": total_exits, "stage_idx": cur_stage_idx},
                    )
    finally:
        vec.close()

    elapsed = max(1e-6, time.perf_counter() - start_time)
    out_summary: dict[str, Any] = {
        "mode": "ppo",
        "device": device,
        "num_envs": config.num_envs,
        "updates": total_target_updates,
        "total_steps": global_step,
        "episodes_completed": total_episodes,
        "exits": total_exits,
        "deaths": total_deaths,
        "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
        "sps": round((global_step - start_step) / elapsed, 1),
        "metrics_path": str(metrics_path),
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
        **last_losses,
    }
    if curriculum is not None:
        out_summary["curriculum_stage"] = curriculum.current_stage
        out_summary["curriculum_promotions"] = curriculum.promotions
        out_summary["curriculum_distribution"] = curriculum.tier_distribution()
    return out_summary


def run_hyperparam_sweep(
    base_config: TrainConfig,
    presets: tuple[str, ...],
    *,
    curriculum_config: CurriculumConfig | None = None,
) -> dict[str, Any]:
    """Run multiple hyperparameter presets, rank results, and report the winning checkpoint."""
    if not presets:
        raise ValueError("presets must be non-empty")
    sweep_name = base_config.run_name or time.strftime("sweep_%Y%m%d_%H%M%S")
    base_run_dir = base_config.run_dir if base_config.run_dir.is_absolute() else (REPO_ROOT / base_config.run_dir)
    sweep_dir = base_run_dir / sweep_name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    stage_order = {stage: idx for idx, stage in enumerate(STAGES)}

    for idx, preset_name in enumerate(presets):
        p = get_preset(preset_name)
        trial_cfg = TrainConfig(
            mode="ppo",
            map_path=base_config.map_path,
            map_name=base_config.map_name,
            map_dir=base_config.map_dir,
            tiers=base_config.tiers,
            num_maps=base_config.num_maps,
            maps_per_tier=base_config.maps_per_tier,
            num_envs=base_config.num_envs,
            total_steps=base_config.total_steps,
            episode_ticks=base_config.episode_ticks,
            seed=base_config.seed + idx,
            device=base_config.device,
            run_dir=sweep_dir,
            run_name=f"{idx:02d}_{preset_name}",
            render_buffers=base_config.render_buffers,
            use_depth=base_config.use_depth,
            dummy_vec=base_config.dummy_vec,
            dry_run=base_config.dry_run,
            log_interval=base_config.log_interval,
            save_interval=base_config.save_interval,
            curriculum=base_config.curriculum,
            replay_mix=p["replay_mix"],
            start_stage=base_config.start_stage,
            curiosity=base_config.curiosity,
        )
        curr_cfg = curriculum_config
        if trial_cfg.curriculum and curr_cfg is None:
            curr_cfg = CurriculumConfig(
                replay_mix_prob=p["replay_mix"],
                gates=scaled_stage_gates(trial_cfg.total_steps, trial_cfg.num_envs),
            )
        summary = run_ppo_training(
            trial_cfg,
            ppo_config=p["ppo_config"],
            reward_config=p["reward_config"],
            intrinsic_config=p["intrinsic_config"] if trial_cfg.curiosity else None,
            curriculum_config=curr_cfg,
        )
        summary["preset"] = preset_name
        results.append(summary)

    ranked = sorted(
        results,
        key=lambda r: (
            stage_order.get(r.get("curriculum_stage", "warmup"), 0),
            int(r.get("exits", 0)),
            float(r.get("mean_return", 0.0)),
        ),
        reverse=True,
    )
    winner = ranked[0]
    md_lines = [
        f"# Hyperparameter Sweep ({sweep_name})",
        "",
        "| Rank | Preset | Stage | Exits | Mean Return | Explained Var | SPS | Checkpoint |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, row in enumerate(ranked, start=1):
        md_lines.append(
            f"| {rank} | {row['preset']} | {row.get('curriculum_stage', '-')} "
            f"| {row['exits']} | {row['mean_return']:.2f} "
            f"| {row.get('explained_variance', 0.0):.3f} | {row['sps']} "
            f"| `{row.get('best_checkpoint') or row['latest_checkpoint']}` |"
        )
    (sweep_dir / "sweep_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    payload = {
        "sweep_name": sweep_name,
        "presets": list(presets),
        "winner_preset": winner["preset"],
        "winner_checkpoint": winner.get("best_checkpoint") or winner["latest_checkpoint"],
        "ranked": ranked,
    }
    (sweep_dir / "sweep_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DOOM RL training CLI (Phase 1 rollout + Phase 2 PPO + Phase 3 curriculum/curiosity)"
    )
    parser.add_argument("--mode", default="ppo", choices=("ppo", "rollout"), help="Training mode")
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP, help="Path to training .wad file")
    parser.add_argument("--map-name", default="MAP01", help="Map lump name inside the WAD")
    parser.add_argument("--map-dir", type=Path, default=None, help="Directory of .wad maps or tier batch")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=TIERS,
        default=None,
        help="Generate procedural maps for these tiers into training/maps/<run_name>",
    )
    parser.add_argument("--num-maps", type=int, default=16, help="Number of generated maps when --tiers is set")
    parser.add_argument("--maps-per-tier", type=int, default=20, help="Generated maps per tier in --curriculum mode")
    parser.add_argument("--num-envs", type=int, default=8, help="Number of vectorized environments")
    parser.add_argument("--total-steps", type=int, default=50_000, help="Total environment steps")
    parser.add_argument("--episode-ticks", type=int, default=2100, help="ViZDoom tick cap per episode")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Output directory for logs")
    parser.add_argument("--run-name", default=None, help="Optional run subdirectory name")
    parser.add_argument("--render-buffers", action="store_true", default=False, help="Enable RGB/depth rendering")
    parser.add_argument("--use-depth", action="store_true", default=False, help="Enable DepthEncoder in DoomActorCritic")
    parser.add_argument("--freeze-backbone", action="store_true", default=False, help="Freeze encoders/GRU; train only policy/value heads")
    parser.add_argument("--dummy-vec", action="store_true", default=False, help="Use in-process DummyVecEnv")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Use synthetic env without doom_env")
    parser.add_argument("--log-interval", type=int, default=256, help="Steps between rollout mode log entries")
    parser.add_argument("--save-interval", type=int, default=10, help="PPO updates between checkpoints")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint .pt to resume from")

    # PPO hyperparameters
    parser.add_argument("--rollout-steps", type=int, default=128, help="Steps per env per PPO update")
    parser.add_argument("--num-minibatches", type=int, default=4, help="Number of env minibatches per epoch")
    parser.add_argument("--chunk-len", type=int, default=32, help="Truncated BPTT sequence chunk length")
    parser.add_argument("--update-epochs", type=int, default=4, help="PPO epochs per rollout")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.98, help="GAE lambda")
    parser.add_argument("--ent-coef", type=float, default=0.005, help="Entropy bonus coefficient")
    parser.add_argument("--exit-potential-scale", type=float, default=0.0,
                        help="Training-only BFS exit/key potential scale (0 disables)")

    # Phase 3 curriculum + curiosity flags
    parser.add_argument("--curriculum", action="store_true", default=False, help="Enable 5-stage tier curriculum")
    parser.add_argument("--replay-mix", type=float, default=0.25, help="Fraction of envs sampling earlier stages")
    parser.add_argument("--start-stage", type=int, default=0, help="Initial curriculum stage index (0..4)")
    parser.add_argument("--stage-min-steps", type=int, default=None, help="Override min_steps for all stages")
    parser.add_argument("--stage-exit-rate", type=float, default=None, help="Override target_exit_rate for stages")
    parser.add_argument("--curiosity", action="store_true", default=False, help="Enable RND + dynamics curiosity")
    parser.add_argument("--int-coef", type=float, default=0.02, help="Scale on normalised intrinsic reward")
    parser.add_argument("--rnd-weight", type=float, default=0.5, help="Weight on RND error in intrinsic reward")
    parser.add_argument("--forward-weight", type=float, default=0.5, help="Weight on forward error in intrinsic reward")

    # Phase 4 presets & hyperparameter sweeps
    parser.add_argument(
        "--preset",
        choices=tuple(HYPERPARAM_PRESETS.keys()),
        default=None,
        help="Apply a tuned hyperparameter preset",
    )
    parser.add_argument(
        "--sweep",
        nargs="+",
        choices=tuple(HYPERPARAM_PRESETS.keys()),
        default=None,
        help="Run a sequential sweep across these presets and rank winners",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        mode=args.mode,
        map_path=args.map,
        map_name=args.map_name,
        map_dir=args.map_dir,
        tiers=tuple(args.tiers) if args.tiers else (),
        num_maps=args.num_maps,
        maps_per_tier=args.maps_per_tier,
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        episode_ticks=args.episode_ticks,
        seed=args.seed,
        device=args.device,
        run_dir=args.run_dir,
        run_name=args.run_name,
        render_buffers=args.render_buffers,
        use_depth=args.use_depth,
        dummy_vec=args.dummy_vec,
        dry_run=args.dry_run,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume=args.resume,
        curriculum=args.curriculum,
        replay_mix=args.replay_mix,
        start_stage=args.start_stage,
        curiosity=args.curiosity,
        freeze_backbone=args.freeze_backbone,
    )
    if config.mode == "rollout":
        summary = run_phase1_rollout(config)
    elif args.sweep:
        curr_cfg = None
        if args.curriculum and (args.stage_min_steps is not None or args.stage_exit_rate is not None):
            default_curr = CurriculumConfig(
                replay_mix_prob=args.replay_mix,
                gates=scaled_stage_gates(config.total_steps, config.num_envs),
            )
            gates = tuple(
                StageGate(
                    stage=g.stage,
                    min_steps=args.stage_min_steps if args.stage_min_steps is not None else g.min_steps,
                    max_steps=g.max_steps,
                    target_exit_rate=(
                        args.stage_exit_rate if args.stage_exit_rate is not None else g.target_exit_rate
                    ),
                )
                for g in default_curr.gates
            )
            curr_cfg = CurriculumConfig(replay_mix_prob=args.replay_mix, gates=gates)
        summary = run_hyperparam_sweep(config, tuple(args.sweep), curriculum_config=curr_cfg)
    else:
        preset = get_preset(args.preset) if args.preset else None
        ppo_cfg = (
            preset["ppo_config"]
            if preset is not None
            else PPOConfig(
                rollout_steps=args.rollout_steps,
                num_minibatches=args.num_minibatches,
                chunk_len=args.chunk_len,
                update_epochs=args.update_epochs,
                lr=args.lr,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                ent_coef=args.ent_coef,
            )
        )
        reward_cfg = preset["reward_config"] if preset is not None else RewardConfig()
        if getattr(args, "exit_potential_scale", 0.0) > 0.0:
            reward_cfg.exit_potential_scale = float(args.exit_potential_scale)
        int_cfg = (
            preset["intrinsic_config"]
            if (preset is not None and args.curiosity)
            else (
                IntrinsicConfig(
                    int_coef=args.int_coef,
                    rnd_weight=args.rnd_weight,
                    forward_weight=args.forward_weight,
                )
                if args.curiosity
                else None
            )
        )
        replay_mix = preset["replay_mix"] if preset is not None else args.replay_mix
        config.replay_mix = replay_mix
        curr_cfg = None
        if args.curriculum:
            default_curr = CurriculumConfig(
                replay_mix_prob=replay_mix,
                gates=scaled_stage_gates(config.total_steps, config.num_envs),
            )
            if args.stage_min_steps is not None or args.stage_exit_rate is not None:
                gates = tuple(
                    StageGate(
                        stage=g.stage,
                        min_steps=args.stage_min_steps if args.stage_min_steps is not None else g.min_steps,
                        max_steps=g.max_steps,
                        target_exit_rate=(
                            args.stage_exit_rate if args.stage_exit_rate is not None else g.target_exit_rate
                        ),
                    )
                    for g in default_curr.gates
                )
                curr_cfg = CurriculumConfig(replay_mix_prob=replay_mix, gates=gates)
            else:
                curr_cfg = default_curr
        summary = run_ppo_training(
            config,
            ppo_config=ppo_cfg,
            reward_config=reward_cfg,
            intrinsic_config=int_cfg,
            curriculum_config=curr_cfg,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
