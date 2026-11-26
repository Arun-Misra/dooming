"""Phase 1 mapgen tests and ViZDoom spike test.

Direct layout/WAD binary tests always run (even when `vizdoom` / `doom_env` are
unavailable); engine-dependent tests skip cleanly via `pytest.importorskip`.
"""

from __future__ import annotations

import struct
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pytest

from training.mapgen.layout import (
    THING_BLUE_KEYCARD,
    THING_PLAYER_1,
    TIERS,
    generate_layout,
)
from training.mapgen.maze import generate as generate_maze
from training.mapgen.wad import (
    ML_TWOSIDED,
    NO_SIDEDEF,
    SPECIAL_DOOR,
    SPECIAL_DOOR_BLUE,
    SPECIAL_EXIT_SWITCH,
    write_wad,
)


def _bfs(grid: np.ndarray, start: tuple[int, int], blocked_sectors: set[int]) -> set[tuple[int, int]]:
    h, w = grid.shape
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen:
                sid = int(grid[nr, nc])
                if sid >= 0 and sid not in blocked_sectors:
                    seen.add((nr, nc))
                    q.append((nr, nc))
    return seen


def _parse_pwad(path: Path) -> dict[str, bytes]:
    data = path.read_bytes()
    ident, numlumps, diroffset = struct.unpack_from("<4sii", data, 0)
    assert ident == b"PWAD"
    assert diroffset + numlumps * 16 == len(data)
    lumps: dict[str, bytes] = {}
    for i in range(numlumps):
        off, size, raw_name = struct.unpack_from("<ii8s", data, diroffset + i * 16)
        name = raw_name.split(b"\x00", 1)[0].decode("ascii")
        assert off + size <= diroffset
        lumps[name] = data[off : off + size]
    return lumps


def test_maze_generate_deterministic_and_bounded():
    a = generate_maze((14, 14), complexity=0.75, density=0.75, seed=42)
    b = generate_maze((14, 14), complexity=0.75, density=0.75, seed=42)
    c = generate_maze((14, 14), complexity=0.75, density=0.75, seed=99)
    assert a.dtype == np.bool_
    assert a.shape == (15, 15)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a[0, :].all() and a[-1, :].all() and a[:, 0].all() and a[:, -1].all()


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_all_tiers_generate_valid_solvable_layouts(tier: str, seed: int):
    layout = generate_layout(tier, seed=seed)
    assert layout.tier == tier
    assert len(layout.sectors) <= 200

    players = [t for t in layout.things if t.thing_type == THING_PLAYER_1]
    assert len(players) == 1

    spawn_cell = layout.meta["spawn_cell"]
    exit_cell = layout.meta["exit_cell"]
    assert layout.grid[spawn_cell] >= 0
    assert layout.grid[exit_cell] >= 0

    # Verify door choke-point invariant
    for door in layout.doors:
        r, c = door.row, door.col
        assert layout.sectors[door.sector_id].is_door
        assert layout.sectors[door.sector_id].ceiling_height == 0
        ew = (
            layout.grid[r, c - 1] >= 0
            and layout.grid[r, c + 1] >= 0
            and layout.grid[r - 1, c] < 0
            and layout.grid[r + 1, c] < 0
        )
        ns = (
            layout.grid[r - 1, c] >= 0
            and layout.grid[r + 1, c] >= 0
            and layout.grid[r, c - 1] < 0
            and layout.grid[r, c + 1] < 0
        )
        assert ew or ns

    locked_sids = {d.sector_id for d in layout.doors if d.locked is not None}
    reached_without_key = _bfs(layout.grid, spawn_cell, locked_sids)
    reached_with_key = _bfs(layout.grid, spawn_cell, set())
    assert exit_cell in reached_with_key

    if tier in ("progression", "gauntlet"):
        assert len(locked_sids) == 1
        assert exit_cell not in reached_without_key
        keys = [t for t in layout.things if t.thing_type == THING_BLUE_KEYCARD]
        assert len(keys) == 1
        key_cell = layout.meta["key_cell"]
        assert key_cell in reached_without_key
    else:
        assert not locked_sids
        assert exit_cell in reached_without_key


@pytest.mark.parametrize("tier", TIERS)
def test_write_wad_binary_structure(tmp_path: Path, tier: str):
    layout = generate_layout(tier, seed=0)
    wad_path = write_wad(layout, tmp_path / f"{tier}.wad", map_name="MAP01")
    assert wad_path.is_file()

    lumps = _parse_pwad(wad_path)
    assert list(lumps.keys()) == ["MAP01", "THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SECTORS"]
    assert lumps["MAP01"] == b""

    n_things = len(lumps["THINGS"]) // 10
    n_lines = len(lumps["LINEDEFS"]) // 14
    n_sides = len(lumps["SIDEDEFS"]) // 30
    n_verts = len(lumps["VERTEXES"]) // 4
    n_secs = len(lumps["SECTORS"]) // 26

    assert n_things == len(layout.things)
    assert n_secs == len(layout.sectors)
    assert len(lumps["THINGS"]) % 10 == 0
    assert len(lumps["LINEDEFS"]) % 14 == 0
    assert len(lumps["SIDEDEFS"]) % 30 == 0
    assert len(lumps["VERTEXES"]) % 4 == 0
    assert len(lumps["SECTORS"]) % 26 == 0

    things = [struct.unpack_from("<hhhHH", lumps["THINGS"], i * 10) for i in range(n_things)]
    linedefs = [struct.unpack_from("<HHHHHHH", lumps["LINEDEFS"], i * 14) for i in range(n_lines)]
    sidedefs = [struct.unpack_from("<hh8s8s8sh", lumps["SIDEDEFS"], i * 30) for i in range(n_sides)]
    sectors = [struct.unpack_from("<hh8s8shhh", lumps["SECTORS"], i * 26) for i in range(n_secs)]

    assert any(t[3] == THING_PLAYER_1 for t in things)

    # Every vertex, sidedef, and sector index must be in bounds; one-sided walls must close cleanly
    one_sided_deg: Counter[int] = Counter()
    specials: Counter[int] = Counter()
    for v1, v2, flags, special, _tag, sf, sb in linedefs:
        assert v1 < n_verts and v2 < n_verts and v1 != v2
        assert sf < n_sides
        assert 0 <= sidedefs[sf][5] < n_secs
        specials[special] += 1
        if sb == NO_SIDEDEF:
            assert not (flags & ML_TWOSIDED)
            one_sided_deg[v1] += 1
            one_sided_deg[v2] += 1
        else:
            assert flags & ML_TWOSIDED
            assert sb < n_sides
            assert 0 <= sidedefs[sb][5] < n_secs
            if special in (SPECIAL_DOOR, SPECIAL_DOOR_BLUE):
                # Door sector is closed (ceiling 0) and sits on back side
                back_sec = sidedefs[sb][5]
                front_sec = sidedefs[sf][5]
                assert sectors[back_sec][1] == 0
                assert sectors[front_sec][1] == 128

    assert all(deg % 2 == 0 for deg in one_sided_deg.values())
    assert specials[SPECIAL_EXIT_SWITCH] == 1
    if tier in ("progression", "gauntlet"):
        assert any(t[3] == THING_BLUE_KEYCARD for t in things)
        assert specials[SPECIAL_DOOR_BLUE] == 2


def test_tier3_map_loads_and_exposes_semantics(tmp_path: Path):
    pytest.importorskip("vizdoom")
    doom_env = pytest.importorskip("doom_env")

    layout = generate_layout("progression", seed=0)
    path = write_wad(layout, tmp_path / "spike_t3.wad")

    env = doom_env.make_env(path, "MAP01", episode_ticks=2100)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["rays"]["hit_type"].shape == (64,)
        assert (obs["vitals"][8:14] == 0).all()  # no keys at spawn
        assert len(env.privileged_state()["sector_floor"]) <= 2048
    finally:
        env.close()
