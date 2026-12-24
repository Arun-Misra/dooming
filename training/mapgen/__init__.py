"""Procedural training-map generation (phase 1–3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from training.mapgen.layout import TIERS, Layout, generate_layout
from training.mapgen.maze import generate as generate_maze
from training.mapgen.wad import write_wad

if TYPE_CHECKING:
    from training.mapgen.batch import (
        DEFAULT_BATCH_COUNT,
        DEFAULT_EVAL_SEEDS_PER_TIER,
        EVAL_SEED_BASE,
        FROZEN_SUITE_VERSION,
        HELD_OUT_SEEDS,
        MapRecord,
        generate_batch,
        generate_eval_suite,
        generate_frozen_suite,
        verify_manifest,
    )

_BATCH_EXPORTS = {
    "DEFAULT_BATCH_COUNT",
    "DEFAULT_EVAL_SEEDS_PER_TIER",
    "EVAL_SEED_BASE",
    "FROZEN_SUITE_VERSION",
    "HELD_OUT_SEEDS",
    "MapRecord",
    "generate_batch",
    "generate_eval_suite",
    "generate_frozen_suite",
    "verify_manifest",
}


def __getattr__(name: str):
    if name in _BATCH_EXPORTS:
        from training.mapgen import batch

        return getattr(batch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_BATCH_COUNT",
    "DEFAULT_EVAL_SEEDS_PER_TIER",
    "EVAL_SEED_BASE",
    "FROZEN_SUITE_VERSION",
    "HELD_OUT_SEEDS",
    "Layout",
    "MapRecord",
    "TIERS",
    "generate_batch",
    "generate_eval_suite",
    "generate_frozen_suite",
    "generate_layout",
    "generate_maze",
    "verify_manifest",
    "write_wad",
]
