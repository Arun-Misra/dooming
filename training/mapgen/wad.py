"""Write a vanilla multi-sector PWAD from a layout. No ACS, no engine mods.

Linedef specials used: 1 (door), 26/27/28 (blue/yellow/red locked door), 11 (exit switch).
Textures come from the bundled freedoom2.wad; see `textures.py`.

Phase 1-3 API: `write_wad(layout, path, map_name="MAP01") -> Path`.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

from training.mapgen.layout import Layout
from training.mapgen.textures import KEY_SPECS

# Doom linedef flags
ML_BLOCKING = 0x0001
ML_TWOSIDED = 0x0004
ML_DONTPEGBOTTOM = 0x0010

# Doom linedef specials
SPECIAL_DOOR = 1
SPECIAL_EXIT_SWITCH = 11
SPECIAL_DOOR_BLUE = 26
SPECIAL_DOOR_YELLOW = 27
SPECIAL_DOOR_RED = 28
LOCKED_DOOR_SPECIALS = frozenset({SPECIAL_DOOR_BLUE, SPECIAL_DOOR_YELLOW, SPECIAL_DOOR_RED})

# Doom thing flags: appear on skill 1-5 in single-player; bit 3 (0x0008) = ambush
THING_FLAGS_ALL_SKILLS = 0x0007
THING_FLAG_AMBUSH = 0x0008

NO_SIDEDEF = 0xFFFF

_THING_STRUCT = struct.Struct("<hhhHH")
_LINEDEF_STRUCT = struct.Struct("<HHHHHHH")
_SIDEDEF_STRUCT = struct.Struct("<hh8s8s8sh")
_VERTEX_STRUCT = struct.Struct("<hh")
_SECTOR_STRUCT = struct.Struct("<hh8s8shhh")
_HEADER_STRUCT = struct.Struct("<4sii")
_DIR_STRUCT = struct.Struct("<ii8s")


@lru_cache(maxsize=64)
def _pack_name(name: str) -> bytes:
    raw = name.upper().encode("ascii")[:8]
    return raw.ljust(8, b"\x00")


def write_wad(layout: Layout, path: str | Path, *, map_name: str = "MAP01") -> Path:
    """Serialize `layout` as a vanilla Doom-format PWAD file and return its Path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grid = layout.grid
    h, w = grid.shape
    cell_size = layout.cell_size
    sectors = layout.sectors

    door_by_sector = {d.sector_id: d for d in layout.doors}

    vertices: list[tuple[int, int]] = []
    vertex_index: dict[tuple[int, int], int] = {}

    def get_vertex(x: int, y: int) -> int:
        key = (x, y)
        idx = vertex_index.get(key)
        if idx is None:
            idx = len(vertices)
            vertices.append(key)
            vertex_index[key] = idx
        return idx

    sidedefs: list[tuple[int, int, str, str, str, int]] = []

    def add_sidedef(sector: int, top: str = "-", mid: str = "-", bottom: str = "-") -> int:
        idx = len(sidedefs)
        sidedefs.append((0, 0, top, bottom, mid, sector))
        return idx

    linedefs: list[tuple[int, int, int, int, int, int, int]] = []

    def add_one_sided(v1: int, v2: int, sector: int, special: int = 0) -> None:
        mid = sectors[sector].wall_tex
        sf = add_sidedef(sector, top="-", mid=mid, bottom="-")
        linedefs.append((v1, v2, ML_BLOCKING | ML_DONTPEGBOTTOM, special, 0, sf, NO_SIDEDEF))

    def add_two_sided(v1: int, v2: int, front_sector: int, back_sector: int) -> None:
        front_is_door = sectors[front_sector].is_door
        back_is_door = sectors[back_sector].is_door
        if front_is_door and not back_is_door:
            raise ValueError("door sector must be on the back side of its linedef")

        if back_is_door:
            door = door_by_sector[back_sector]
            if door.locked is not None:
                key_spec = KEY_SPECS[door.locked]
                special = key_spec.door_special
                top_tex = key_spec.door_texture
            else:
                special = SPECIAL_DOOR
                top_tex = "BIGDOOR2"
            sf = add_sidedef(front_sector, top=top_tex, mid="-", bottom="-")
            sb = add_sidedef(back_sector, top="-", mid="-", bottom="-")
            linedefs.append((v1, v2, ML_TWOSIDED, special, 0, sf, sb))
        else:
            sf = add_sidedef(front_sector)
            sb = add_sidedef(back_sector)
            linedefs.append((v1, v2, ML_TWOSIDED, 0, 0, sf, sb))

    exit_r, exit_c, exit_dir = layout.exit_edge

    for r in range(h):
        y_bot = (h - 1 - r) * cell_size
        y_top = (h - r) * cell_size
        for c in range(w):
            s = int(grid[r, c])
            if s < 0:
                continue
            x_left = c * cell_size
            x_right = (c + 1) * cell_size

            v_nw = get_vertex(x_left, y_top)
            v_ne = get_vertex(x_right, y_top)
            v_se = get_vertex(x_right, y_bot)
            v_sw = get_vertex(x_left, y_bot)

            s_n = int(grid[r - 1, c]) if r > 0 else -1
            if s_n < 0:
                sp = SPECIAL_EXIT_SWITCH if (r, c, "N") == (exit_r, exit_c, exit_dir) else 0
                add_one_sided(v_nw, v_ne, s, special=sp)
            elif s_n != s:
                if sectors[s].is_door:
                    add_two_sided(v_ne, v_nw, front_sector=s_n, back_sector=s)
                else:
                    add_two_sided(v_nw, v_ne, front_sector=s, back_sector=s_n)

            s_s = int(grid[r + 1, c]) if r + 1 < h else -1
            if s_s < 0:
                sp = SPECIAL_EXIT_SWITCH if (r, c, "S") == (exit_r, exit_c, exit_dir) else 0
                add_one_sided(v_se, v_sw, s, special=sp)

            s_w = int(grid[r, c - 1]) if c > 0 else -1
            if s_w < 0:
                sp = SPECIAL_EXIT_SWITCH if (r, c, "W") == (exit_r, exit_c, exit_dir) else 0
                add_one_sided(v_sw, v_nw, s, special=sp)
            elif s_w != s:
                if sectors[s].is_door:
                    add_two_sided(v_nw, v_sw, front_sector=s_w, back_sector=s)
                else:
                    add_two_sided(v_sw, v_nw, front_sector=s, back_sector=s_w)

            s_e = int(grid[r, c + 1]) if c + 1 < w else -1
            if s_e < 0:
                sp = SPECIAL_EXIT_SWITCH if (r, c, "E") == (exit_r, exit_c, exit_dir) else 0
                add_one_sided(v_ne, v_se, s, special=sp)

    things_buf = bytearray(len(layout.things) * _THING_STRUCT.size)
    for i, t in enumerate(layout.things):
        flags = THING_FLAGS_ALL_SKILLS | (THING_FLAG_AMBUSH if t.ambush else 0)
        _THING_STRUCT.pack_into(things_buf, i * _THING_STRUCT.size, t.x, t.y, t.angle, t.thing_type, flags)

    linedefs_buf = bytearray(len(linedefs) * _LINEDEF_STRUCT.size)
    for i, ld in enumerate(linedefs):
        _LINEDEF_STRUCT.pack_into(linedefs_buf, i * _LINEDEF_STRUCT.size, *ld)

    sidedefs_buf = bytearray(len(sidedefs) * _SIDEDEF_STRUCT.size)
    for i, (xo, yo, top, bot, mid, sec) in enumerate(sidedefs):
        _SIDEDEF_STRUCT.pack_into(
            sidedefs_buf,
            i * _SIDEDEF_STRUCT.size,
            xo,
            yo,
            _pack_name(top),
            _pack_name(bot),
            _pack_name(mid),
            sec,
        )

    vertices_buf = bytearray(len(vertices) * _VERTEX_STRUCT.size)
    for i, (vx, vy) in enumerate(vertices):
        _VERTEX_STRUCT.pack_into(vertices_buf, i * _VERTEX_STRUCT.size, vx, vy)

    sectors_buf = bytearray(len(sectors) * _SECTOR_STRUCT.size)
    for i, sec in enumerate(sectors):
        _SECTOR_STRUCT.pack_into(
            sectors_buf,
            i * _SECTOR_STRUCT.size,
            sec.floor_height,
            sec.ceiling_height,
            _pack_name(sec.floor_tex),
            _pack_name(sec.ceiling_tex),
            sec.light_level,
            0,
            0,
        )

    lumps: list[tuple[str, bytes | bytearray]] = [
        (map_name.upper(), b""),
        ("THINGS", things_buf),
        ("LINEDEFS", linedefs_buf),
        ("SIDEDEFS", sidedefs_buf),
        ("VERTEXES", vertices_buf),
        ("SECTORS", sectors_buf),
    ]

    header_size = _HEADER_STRUCT.size
    total_payload = sum(len(p) for _, p in lumps)
    out = bytearray(header_size + total_payload + len(lumps) * _DIR_STRUCT.size)
    offset = header_size
    dir_pos = header_size + total_payload
    for i, (name, payload) in enumerate(lumps):
        plen = len(payload)
        if plen:
            out[offset : offset + plen] = payload
        _DIR_STRUCT.pack_into(out, dir_pos + i * _DIR_STRUCT.size, offset, plen, _pack_name(name))
        offset += plen
    _HEADER_STRUCT.pack_into(out, 0, b"PWAD", len(lumps), dir_pos)
    out_path.write_bytes(out)
    return out_path
