"""Batch map generation, held-out evaluation seed suite, and frozen suite verification (Phase 2–3).

Generates deterministic training batches (default: 500 maps across tiers) and a
strictly disjoint held-out evaluation suite with a SHA-256-verified JSON manifest.
Uses ``pathlib`` and ``spawn`` subprocess workers for Windows/macOS/Linux safety.

CLI usage:
    python -m training.mapgen.batch --out-dir training/maps/train --count 500
    python -m training.mapgen.batch --eval-suite --out-dir training/maps/eval
    python -m training.mapgen.batch --freeze-suite --out-dir training/maps/frozen --workers 4
    python -m training.mapgen.batch --verify training/maps/frozen/train/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from training.mapgen.layout import TIERS, generate_layout
from training.mapgen.wad import write_wad

FROZEN_SUITE_VERSION = "phase3-v1"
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
    key_colors: list[str]
    wing_side: str | None
    enemies: int
    ambush_enemies: int
    pickups: int
    sha256: str


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generate_one(task: tuple[str, int, str, str, str]) -> MapRecord:
    tier, seed, split, wad_path_str, map_name = task
    layout = generate_layout(tier, seed=seed)
    wad_path = write_wad(layout, Path(wad_path_str), map_name=map_name)
    enemies = sum(1 for t in layout.things if t.role == "enemy")
    ambush_enemies = sum(1 for t in layout.things if t.role == "enemy" and t.ambush)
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
        key_colors=list(layout.meta.get("key_colors", [])),
        wing_side=layout.meta.get("wing_side"),
        enemies=enemies,
        ambush_enemies=ambush_enemies,
        pickups=pickups,
        sha256=_sha256_file(wad_path),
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
        "schema_version": 2,
        "suite_version": FROZEN_SUITE_VERSION,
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


def generate_frozen_suite(
    out_dir: str | Path,
    *,
    train_count: int = DEFAULT_BATCH_COUNT,
    eval_seeds_per_tier: int = DEFAULT_EVAL_SEEDS_PER_TIER,
    tiers: Sequence[str] = TIERS,
    workers: int = 1,
) -> dict[str, list[MapRecord]]:
    """Generate both the frozen training batch (`train/`) and held-out suite (`eval/`)."""
    root = Path(out_dir)
    train_records = generate_batch(
        root / "train",
        count=train_count,
        tiers=tiers,
        seed_start=0,
        split="train",
        workers=workers,
    )
    eval_records = generate_eval_suite(
        root / "eval",
        tiers=tiers,
        seeds_per_tier=eval_seeds_per_tier,
        workers=workers,
    )
    summary = {
        "suite_version": FROZEN_SUITE_VERSION,
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "train_manifest": (root / "train" / "manifest.json").as_posix(),
        "eval_manifest": (root / "eval" / "manifest.json").as_posix(),
    }
    (root / "suite_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"train": train_records, "eval": eval_records}


def verify_manifest(manifest_path: str | Path) -> tuple[bool, list[str]]:
    """Verify every WAD referenced in `manifest.json` exists and matches its SHA-256 digest."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        return False, [f"Manifest not found: {mpath}"]
    payload = json.loads(mpath.read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in payload.get("maps", []):
        wad_file = Path(entry["wad_path"])
        if not wad_file.is_file():
            errors.append(f"Missing WAD: {wad_file}")
            continue
        expected_hash = entry.get("sha256")
        if expected_hash and _sha256_file(wad_file) != expected_hash:
            errors.append(f"SHA-256 mismatch: {wad_file}")
    return len(errors) == 0, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate procedural DOOM training/eval WAD batches")
    parser.add_argument("--out-dir", type=Path, default=Path("training/maps/train"), help="Output directory")
    parser.add_argument("--count", type=int, default=DEFAULT_BATCH_COUNT, help="Number of training maps to generate")
    parser.add_argument("--seed-start", type=int, default=0, help="Starting seed for training batch")
    parser.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS), help="Tiers to include")
    parser.add_argument("--workers", type=int, default=1, help="Spawn worker processes (1 = sequential)")
    parser.add_argument("--eval-suite", action="store_true", help="Generate held-out evaluation suite instead")
    parser.add_argument("--freeze-suite", action="store_true", help="Generate full frozen train + eval suite")
    parser.add_argument("--seeds-per-tier", type=int, default=DEFAULT_EVAL_SEEDS_PER_TIER, help="Eval maps per tier")
    parser.add_argument("--verify", type=Path, default=None, help="Verify an existing manifest.json by SHA-256")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify is not None:
        ok, errors = verify_manifest(args.verify)
        print(json.dumps({"ok": ok, "errors": errors}))
        return 0 if ok else 1

    if args.freeze_suite:
        suite = generate_frozen_suite(
            args.out_dir,
            train_count=args.count,
            eval_seeds_per_tier=args.seeds_per_tier,
            tiers=args.tiers,
            workers=args.workers,
        )
        print(
            json.dumps(
                {
                    "suite_version": FROZEN_SUITE_VERSION,
                    "train_count": len(suite["train"]),
                    "eval_count": len(suite["eval"]),
                    "summary": str(args.out_dir / "suite_summary.json"),
                }
            )
        )
        return 0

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
