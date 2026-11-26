"""Batch map generation and held-out evaluation seed suite (Phase 2).

Generates deterministic training batches (default: 500 maps across tiers) and a
strictly disjoint held-out evaluation suite with a JSON manifest. Uses ``pathlib``
and ``spawn`` subprocess workers for Windows/macOS/Linux compatibility.

CLI usage:
    python -m training.mapgen.batch --out-dir training/maps/train --count 500
    python -m training.mapgen.batch --eval-suite --out-dir training/maps/eval
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from training.mapgen.layout import TIERS, generate_layout
from training.mapgen.wad import write_wad

DEFAULT_BATCH_COUNT = 500
EVAL_SEED_BASE = 1_000_000
DEFAULT_EVAL_SEEDS_PER_TIER = 10

# Deterministic held-out seeds per tier, disjoint from training seeds [0, EVAL_SEED_BASE).
HELD_OUT_SEEDS: dict[str, tuple[int, ...]] = {
    tier: tuple(EVAL_SEED_BASE + idx * 10_000 + offset for offset in range(DEFAULT_EVAL_SEEDS_PER_TIER))
    for idx, tier in enumerate(TIERS)
}


@dataclass(frozen=True)
class MapRecord:
    tier: str
    seed: int
    split: str
    wad_path: str
    map_name: str
    sectors: int
    doors: int
    locked_doors: int
    key_color: str | None
    wing_side: str | None
    enemies: int
    pickups: int


def _generate_one(task: tuple[str, int, str, str, str]) -> MapRecord:
    tier, seed, split, wad_path_str, map_name = task
    layout = generate_layout(tier, seed=seed)
    wad_path = write_wad(layout, Path(wad_path_str), map_name=map_name)
    enemies = sum(1 for t in layout.things if t.role == "enemy")
    pickups = sum(1 for t in layout.things if t.role in ("health", "ammo", "weapon"))
    locked_doors = sum(1 for d in layout.doors if d.locked is not None)
    return MapRecord(
        tier=tier,
        seed=seed,
        split=split,
        wad_path=wad_path.as_posix(),
        map_name=map_name,
        sectors=len(layout.sectors),
        doors=len(layout.doors),
        locked_doors=locked_doors,
        key_color=layout.meta.get("key_color"),
        wing_side=layout.meta.get("wing_side"),
        enemies=enemies,
        pickups=pickups,
    )


def _run_tasks(tasks: list[tuple[str, int, str, str, str]], workers: int) -> list[MapRecord]:
    if workers <= 1 or len(tasks) <= 1:
        return [_generate_one(task) for task in tasks]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_generate_one, tasks, chunksize=max(1, len(tasks) // (workers * 2))))


def _write_manifest(out_dir: Path, split: str, records: list[MapRecord]) -> Path:
    manifest_path = out_dir / "manifest.json"
    by_tier: dict[str, int] = {}
    for rec in records:
        by_tier[rec.tier] = by_tier.get(rec.tier, 0) + 1
    payload = {
        "schema_version": 1,
        "split": split,
        "count": len(records),
        "by_tier": by_tier,
        "maps": [asdict(rec) for rec in records],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def generate_batch(
    out_dir: str | Path,
    *,
    count: int = DEFAULT_BATCH_COUNT,
    tiers: Sequence[str] = TIERS,
    seed_start: int = 0,
    split: str = "train",
    map_name: str = "MAP01",
    workers: int = 1,
) -> list[MapRecord]:
    """Generate `count` maps distributed across `tiers` and write `manifest.json`."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    tier_list = tuple(tiers)
    if not tier_list:
        raise ValueError("tiers must be non-empty")
    for tier in tier_list:
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    held_out_all = {s for seeds in HELD_OUT_SEEDS.values() for s in seeds}
    tasks: list[tuple[str, int, str, str, str]] = []
    for idx in range(count):
        tier = tier_list[idx % len(tier_list)]
        seed = seed_start + idx
        if split == "train" and seed in held_out_all:
            raise ValueError(f"Training seed {seed} collides with held-out evaluation seeds")
        wad_path = root / tier / f"{tier}_{seed:06d}.wad"
        tasks.append((tier, seed, split, str(wad_path), map_name))

    records = _run_tasks(tasks, workers=workers)
    _write_manifest(root, split=split, records=records)
    return records


def generate_eval_suite(
    out_dir: str | Path,
    *,
    tiers: Sequence[str] = TIERS,
    seeds_per_tier: int = DEFAULT_EVAL_SEEDS_PER_TIER,
    map_name: str = "MAP01",
    workers: int = 1,
) -> list[MapRecord]:
    """Generate the fixed held-out evaluation map suite from `HELD_OUT_SEEDS`."""
    if seeds_per_tier <= 0:
        raise ValueError(f"seeds_per_tier must be positive, got {seeds_per_tier}")
    tier_list = tuple(tiers)
    if not tier_list:
        raise ValueError("tiers must be non-empty")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, int, str, str, str]] = []
    for tier_idx, tier in enumerate(tier_list):
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
        base_seeds = HELD_OUT_SEEDS[tier]
        if seeds_per_tier <= len(base_seeds):
            seeds = base_seeds[:seeds_per_tier]
        else:
            seeds = tuple(EVAL_SEED_BASE + tier_idx * 10_000 + off for off in range(seeds_per_tier))
        for seed in seeds:
            wad_path = root / tier / f"eval_{tier}_{seed}.wad"
            tasks.append((tier, seed, "eval", str(wad_path), map_name))

    records = _run_tasks(tasks, workers=workers)
    _write_manifest(root, split="eval", records=records)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate procedural DOOM training/eval WAD batches")
    parser.add_argument("--out-dir", type=Path, default=Path("training/maps/train"), help="Output directory")
    parser.add_argument("--count", type=int, default=DEFAULT_BATCH_COUNT, help="Number of training maps to generate")
    parser.add_argument("--seed-start", type=int, default=0, help="Starting seed for training batch")
    parser.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS), help="Tiers to include")
    parser.add_argument("--workers", type=int, default=1, help="Spawn worker processes (1 = sequential)")
    parser.add_argument("--eval-suite", action="store_true", help="Generate held-out evaluation suite instead")
    parser.add_argument("--seeds-per-tier", type=int, default=DEFAULT_EVAL_SEEDS_PER_TIER, help="Eval maps per tier")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.eval_suite:
        records = generate_eval_suite(
            args.out_dir,
            tiers=args.tiers,
            seeds_per_tier=args.seeds_per_tier,
            workers=args.workers,
        )
    else:
        records = generate_batch(
            args.out_dir,
            count=args.count,
            tiers=args.tiers,
            seed_start=args.seed_start,
            workers=args.workers,
        )
    print(json.dumps({"count": len(records), "out_dir": str(args.out_dir), "manifest": str(args.out_dir / "manifest.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
