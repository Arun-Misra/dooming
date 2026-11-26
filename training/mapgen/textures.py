"""Freedoom2-compatible texture and flat presets for generated PWADs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Theme:
    wall: str
    alt_wall: str
    floor: str
    alt_floor: str
    ceiling: str
    door: str = "BIGDOOR2"
    locked_blue_door: str = "DOORBLU"
    door_track: str = "DOORTRAK"
    exit_wall: str = "GRAY1"
    exit_floor: str = "GATE3"


THEMES: tuple[Theme, ...] = (
    Theme(wall="STARTAN2", alt_wall="STONE2", floor="FLOOR0_1", alt_floor="FLOOR4_8", ceiling="CEIL1_1"),
    Theme(wall="STONE2", alt_wall="GRAY1", floor="FLOOR4_8", alt_floor="FLOOR0_1", ceiling="CEIL1_1"),
    Theme(wall="BROWN1", alt_wall="STONE2", floor="FLAT14", alt_floor="FLOOR0_1", ceiling="CEIL1_1"),
    Theme(wall="GRAY1", alt_wall="BROWN1", floor="FLOOR0_1", alt_floor="FLAT5_4", ceiling="CEIL1_1"),
)


def pick_theme(rng: np.random.Generator) -> Theme:
    """Select a Freedoom2-verified texture/flat palette deterministically."""
    return THEMES[int(rng.integers(0, len(THEMES)))]
