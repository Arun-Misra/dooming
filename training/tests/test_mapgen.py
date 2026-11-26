"""Phase 1–3 mapgen tests and ViZDoom spike test.

Direct layout/WAD/batch tests always run (even when `vizdoom` / `doom_env` are
unavailable); engine-dependent tests skip cleanly via `pytest.importorskip`.
"""

from __future__ import annotations

import json
import struct
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pytest

from training.mapgen.batch import (
    EVAL_SEED_BASE,
    FROZEN_SUITE_VERSION,
    HELD_OUT_SEEDS,
    generate_batch,
    generate_eval_suite,
    generate_frozen_suite,
    verify_manifest,
)
from training.mapgen.layout import (
    THING_BLUE_KEYCARD,
    THING_PLAYER_1,
    TIERS,
    generate_layout,
)
from training.mapgen.maze import generate as generate_maze
from training.mapgen.textures import KEY_COLORS, KEY_SPECS
from training.mapgen.wad import (
    LOCKED_DOOR_SPECIALS,
    ML_TWOSIDED,
    NO_SIDEDEF,
    SPECIAL_DOOR,
    SPECIAL_EXIT_SWITCH,
    THING_FLAG_AMBUSH,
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
@pytest.mark.parametrize("seed", [0, 1, 7, 13, 29])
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

    locked_doors = [d for d in layout.doors if d.locked is not None]
    locked_sids = {d.sector_id for d in locked_doors}
    reached_no_keys = _bfs(layout.grid, spawn_cell, locked_sids)
    reached_all = _bfs(layout.grid, spawn_cell, set())
    assert exit_cell in reached_all

    if tier == "progression":
        assert len(locked_doors) == 1
        assert exit_cell not in reached_no_keys
        key_color = layout.meta["key_color"]
        assert key_color in KEY_SPECS
        keys = [t for t in layout.things if t.thing_type == KEY_SPECS[key_color].thing_type]
        assert len(keys) == 1
        assert layout.meta["key_cell"] in reached_no_keys
    elif tier == "gauntlet":
        assert len(locked_doors) == 2
        key_colors = layout.meta["key_colors"]
        key_cells = layout.meta["key_cells"]
        assert len(key_colors) == 2 and len(set(key_colors)) == 2
        assert len(key_cells) == 2
        # Stage 1: only key 1 is reachable without keys
        assert key_cells[0] in reached_no_keys
        assert key_cells[1] not in reached_no_keys
        assert exit_cell not in reached_no_keys
        # Stage 2: unlocking door 1 reaches key 2, but exit still requires door 2
        reached_after_lock1 = _bfs(layout.grid, spawn_cell, {locked_doors[1].sector_id})
        assert key_cells[1] in reached_after_lock1
        assert exit_cell not in reached_after_lock1
        # Ambush enemies + scarce pickups check
        enemies = [t for t in layout.things if t.role == "enemy"]
        ambushers = [t for t in enemies if t.ambush]
        pickups = [t for t in layout.things if t.role in ("health", "ammo")]
        assert len(enemies) >= 6
        assert len(ambushers) >= 3
        assert len(pickups) <= 2
    else:
        assert not locked_sids
        assert exit_cell in reached_no_keys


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
            if special == SPECIAL_DOOR or special in LOCKED_DOOR_SPECIALS:
                back_sec = sidedefs[sb][5]
                front_sec = sidedefs[sf][5]
                assert sectors[back_sec][1] == 0
                assert sectors[front_sec][1] >= 112

    assert all(deg % 2 == 0 for deg in one_sided_deg.values())
    assert specials[SPECIAL_EXIT_SWITCH] == 1
    if tier == "progression":
        key_spec = KEY_SPECS[layout.meta["key_color"]]
        assert any(t[3] == key_spec.thing_type for t in things)
        assert specials[key_spec.door_special] == 2
    elif tier == "gauntlet":
        for kcolor in layout.meta["key_colors"]:
            key_spec = KEY_SPECS[kcolor]
            assert any(t[3] == key_spec.thing_type for t in things)
            assert specials[key_spec.door_special] == 2
        assert any((t[4] & THING_FLAG_AMBUSH) != 0 for t in things)


def test_domain_randomisation_keys_wings_and_themes(tmp_path: Path):
    seen_keys = set()
    seen_wings = set()
    seen_ceilings = set()
    seen_lights = set()

    for seed in range(40):
        lay = generate_layout("progression", seed=seed)
        seen_keys.add(lay.meta["key_color"])
        seen_wings.add(lay.meta["wing_side"])
        for sec in lay.sectors:
            if not sec.is_door:
                seen_ceilings.add(sec.ceiling_height)
                seen_lights.add(sec.light_level)

    assert seen_keys == set(KEY_COLORS)
    assert seen_wings == {"N", "S", "E", "W"}
    assert len(seen_ceilings) >= 2
    assert len(seen_lights) >= 3

    for color in KEY_COLORS:
        lay = generate_layout("progression", seed=5, key_color=color)
        wad_path = write_wad(lay, tmp_path / f"key_{color}.wad")
        lumps = _parse_pwad(wad_path)
        n_lines = len(lumps["LINEDEFS"]) // 14
        n_sides = len(lumps["SIDEDEFS"]) // 30
        linedefs = [struct.unpack_from("<HHHHHHH", lumps["LINEDEFS"], i * 14) for i in range(n_lines)]
        sidedefs = [struct.unpack_from("<hh8s8s8sh", lumps["SIDEDEFS"], i * 30) for i in range(n_sides)]
        key_spec = KEY_SPECS[color]
        locked_lines = [ld for ld in linedefs if ld[3] == key_spec.door_special]
        assert len(locked_lines) == 2
        for ld in locked_lines:
            top_tex = sidedefs[ld[5]][2].split(b"\x00", 1)[0].decode("ascii")
            assert top_tex == key_spec.door_texture


def test_batch_and_held_out_eval_suite(tmp_path: Path):
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"

    train_records = generate_batch(train_dir, count=15, workers=2)
    assert len(train_records) == 15
    assert (train_dir / "manifest.json").is_file()
    train_manifest = json.loads((train_dir / "manifest.json").read_text(encoding="utf-8"))
    assert train_manifest["split"] == "train"
    assert train_manifest["suite_version"] == FROZEN_SUITE_VERSION
    assert train_manifest["count"] == 15
    for rec in train_records:
        assert Path(rec.wad_path).is_file()
        assert rec.seed < EVAL_SEED_BASE
        assert len(rec.sha256) == 64

    eval_records = generate_eval_suite(eval_dir, seeds_per_tier=3, workers=1)
    assert len(eval_records) == 3 * len(TIERS)
    eval_manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    assert eval_manifest["split"] == "eval"

    train_seeds = {r.seed for r in train_records}
    eval_seeds = {r.seed for r in eval_records}
    assert train_seeds.isdisjoint(eval_seeds)

    sample_eval_seed = HELD_OUT_SEEDS["warmup"][0]
    with pytest.raises(ValueError, match="collides"):
        generate_batch(tmp_path / "bad", count=1, seed_start=sample_eval_seed)


def test_frozen_suite_and_sha256_verification(tmp_path: Path):
    frozen_dir = tmp_path / "frozen"
    suite = generate_frozen_suite(frozen_dir, train_count=10, eval_seeds_per_tier=2, workers=2)
    assert len(suite["train"]) == 10
    assert len(suite["eval"]) == 2 * len(TIERS)
    assert (frozen_dir / "suite_summary.json").is_file()

    ok, errors = verify_manifest(frozen_dir / "train" / "manifest.json")
    assert ok and errors == []
    ok_eval, errors_eval = verify_manifest(frozen_dir / "eval" / "manifest.json")
    assert ok_eval and errors_eval == []

    # Corrupting one WAD must be caught by verify_manifest
    first_wad = Path(suite["train"][0].wad_path)
    first_wad.write_bytes(first_wad.read_bytes() + b"\x00")
    ok_bad, errors_bad = verify_manifest(frozen_dir / "train" / "manifest.json")
    assert not ok_bad and len(errors_bad) == 1


def test_frozen_suite_reproducibility(tmp_path: Path):
    seq_dir = tmp_path / "seq"
    par_dir = tmp_path / "par"
    seq = generate_frozen_suite(seq_dir, train_count=10, eval_seeds_per_tier=2, workers=1)
    par = generate_frozen_suite(par_dir, train_count=10, eval_seeds_per_tier=2, workers=2)
    assert [r.sha256 for r in seq["train"]] == [r.sha256 for r in par["train"]]
    assert [r.sha256 for r in seq["eval"]] == [r.sha256 for r in par["eval"]]


def test_tier3_map_loads_and_exposes_semantics(tmp_path: Path):
    pytest.importorskip("vizdoom")
    doom_env = pytest.importorskip("doom_env")

    layout = generate_layout("progression", seed=0, key_color="blue")
    path = write_wad(layout, tmp_path / "spike_t3.wad")

    env = doom_env.make_env(path, "MAP01", episode_ticks=2100)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["rays"]["hit_type"].shape == (64,)
        assert (obs["vitals"][8:14] == 0).all()  # no keys at spawn
        assert len(env.privileged_state()["sector_floor"]) <= 2048
        assert any(t.thing_type == THING_BLUE_KEYCARD for t in layout.things)
    finally:
        env.close()
