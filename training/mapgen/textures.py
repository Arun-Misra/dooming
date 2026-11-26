"""Freedoom2-compatible texture, lighting, and keycard presets for generated PWADs."""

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
    door_track: str = "DOORTRAK"
    exit_wall: str = "SW1BRN1"
    exit_floor: str = "GATE3"


@dataclass(frozen=True)
class KeySpec:
    color: str
    thing_type: int
    door_special: int
    door_texture: str


KEY_SPECS: dict[str, KeySpec] = {
    "blue": KeySpec(color="blue", thing_type=5, door_special=26, door_texture="DOORBLU"),
    "yellow": KeySpec(color="yellow", thing_type=6, door_special=27, door_texture="DOORYEL"),
    "red": KeySpec(color="red", thing_type=13, door_special=28, door_texture="DOORRED"),
}
KEY_COLORS: tuple[str, ...] = ("blue", "yellow", "red")

CEILING_HEIGHTS: tuple[int, ...] = (112, 128, 144, 160)
LIGHT_LEVELS: tuple[int, ...] = (144, 160, 176, 192, 208, 224)

THEMES: tuple[Theme, ...] = (
    Theme(wall="STARTAN2", alt_wall="STONE2", floor="FLOOR0_1", alt_floor="FLOOR4_8", ceiling="CEIL1_1"),
    Theme(wall="STONE2", alt_wall="GRAY1", floor="FLOOR4_8", alt_floor="FLOOR0_1", ceiling="CEIL1_1"),
    Theme(wall="BROWN1", alt_wall="STONE2", floor="FLAT14", alt_floor="FLOOR0_1", ceiling="CEIL1_1"),
    Theme(wall="GRAY1", alt_wall="BROWN1", floor="FLOOR0_1", alt_floor="FLAT5_4", ceiling="CEIL1_1"),
    Theme(wall="STARTAN2", alt_wall="BROWN1", floor="FLAT5_4", alt_floor="FLOOR4_8", ceiling="FLOOR0_1"),
    Theme(wall="STONE2", alt_wall="STARTAN2", floor="FLAT14", alt_floor="FLAT5_4", ceiling="CEIL1_1"),
)


def pick_theme(rng: np.random.Generator) -> Theme:
    """Select a Freedoom2-verified texture/flat palette deterministically."""
    return THEMES[int(rng.integers(0, len(THEMES)))]


def pick_key_spec(rng: np.random.Generator, color: str | None = None) -> KeySpec:
    """Select a keycard/locked-door preset (random color by default)."""
    if color is None:
        color = KEY_COLORS[int(rng.integers(0, len(KEY_COLORS)))]
    if color not in KEY_SPECS:
        raise ValueError(f"Unknown key color {color!r}; expected one of {KEY_COLORS}")
    return KEY_SPECS[color]
