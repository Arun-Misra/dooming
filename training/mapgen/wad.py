"""Write a vanilla multi-sector PWAD from a layout. No ACS, no engine mods.

Linedef specials used: 1 (door), 26 (blue locked door), 11 (exit switch).
Textures come from the bundled freedoom2.wad; see `textures.py` (phase 1).

Phase 1 target API: `write_wad(layout, path, map_name="MAP01") -> Path`.
"""

from __future__ import annotations
from pathlib import Path


def write_wad(layout, path: str | Path, *, map_name: str = "MAP01") -> Path:
    raise NotImplementedError("phase 1: emit MAP01 lumps (omgifol or raw PWAD writer)")
