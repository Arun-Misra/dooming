"""Map semantics on top of the maze: rooms, doors, key -> locked door -> exit.

Tier presets mirror the hidden evaluation suite (see docs/EVALUATION.md):
combat, exploration, progression, gauntlet, plus a `warmup` stage for training.

Phase 1 target API: `generate_layout(tier, seed) -> Layout`, where `Layout` is a
plain description (grid, sectors, doors, things) consumed by `wad.write_wad`.
"""

from __future__ import annotations

TIERS = ("warmup", "combat", "exploration", "progression", "gauntlet")


def generate_layout(tier: str, seed: int):
    raise NotImplementedError("phase 1: room carving, door/key/exit placement")
