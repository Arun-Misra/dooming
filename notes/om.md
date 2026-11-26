# Om — work log

Branch: `om` · Role: procedural maps (macOS, cross-platform owner)
Owns: `training/mapgen/**`, `training/tests/test_mapgen.py`, platform
compatibility of training entry points.

macOS reminders: no `os.fork`, no `/proc`, no `sched_setaffinity`, use `pathlib`,
`pytest.importorskip("vizdoom")` for tests that need the engine.

Rules: append to the phase you are working in, commit this file at least once per
session, and complete the phase report before opening the phase PR to `dev`.

---

## Phase 1 — Maps & plumbing

**Log**
- Rebased `om` onto `origin/dev` (`0c2cdd3`).
- Inspected `maps/two_rooms.wad` and `tests/fixtures/*.wad` to verify Freedoom2 textures/flats and sector/door/exit semantics.
- Implemented `training/mapgen/maze.py`: ported Microsoft MazeExplorer's `Maze.create_maze` (`generate(size, *, complexity, density, seed)`) keeping the MIT header intact and using `np.random.default_rng(seed)`.
- Implemented `training/mapgen/textures.py`: Freedoom2-verified wall/door/floor/ceiling `Theme` palettes (`STARTAN2`, `STONE2`, `GRAY1`, `BROWN1`, `BIGDOOR2`, `DOORBLU`, `DOORTRAK`, `FLOOR0_1`, `FLOOR4_8`, `FLAT14`, `FLAT5_4`, `GATE3`, `CEIL1_1`).
- Implemented `training/mapgen/layout.py`: `Layout`, `SectorSpec`, `DoorSpec`, `ThingSpec`, and `generate_layout(tier, seed)` across all 5 tiers (`warmup`, `combat`, `exploration`, `progression`, `gauntlet`), carving rooms, ensuring full connectivity, enforcing 1-cell choke-point doors, and guaranteeing an unbypassable blue locked door (`26`) + reachable blue keycard (`thing 5`) before the exit wing on `progression`/`gauntlet`.
- Implemented `training/mapgen/wad.py`: pure-Python Doom-format multi-sector PWAD writer (`write_wad(layout, path, map_name="MAP01") -> Path`) emitting `MAP01`, `THINGS`, `LINEDEFS`, `SIDEDEFS`, `VERTEXES`, `SECTORS` with specials `1` (door), `26` (blue locked door), and `11` (exit switch).
- Updated `training/mapgen/__init__.py` exports and `training/tests/test_mapgen.py` with direct layout/WAD binary checks plus `pytest.importorskip`-gated `doom_env` spike test.

**Phase report** (at phase end)
- Done: `maze.py`, `textures.py`, `layout.py`, `wad.py`, `training/mapgen/__init__.py`, and `training/tests/test_mapgen.py` implemented (Phase 1 code complete).
- Verified by (commands + result):
  - Executed `test_maze_generate_deterministic_and_bounded`, `test_all_tiers_generate_valid_solvable_layouts` (5 tiers × 5 seeds = 25 cases), and `test_write_wad_binary_structure` (5 tiers) via `python3`: all 31 checks passed (closed 1-sided contours, valid vertex/sidedef/sector indices, door sectors `ceiling_height=0`, specials `1`/`26`/`11`, key-before-lock BFS solvability).
  - 250-map stress test (`50 seeds × 5 tiers`) completed in `0.89s`, max `13` sectors (well under `2048` limit).
- Blocked / risks:
  - `env/` (`doom-env`) is missing from the repository (`git ls-files` has no `env/` files — likely ignored by `ENV/` in `.gitignore` on a case-insensitive filesystem when `143d4e3` was committed), and `uv` / `pytest` / `vizdoom` are not installed locally on this Mac.
  - Because `env/` is absent, `validate.py` exits with code `2` (`doom_env is not installed`) and `test_tier3_map_loads_and_exposes_semantics` (including the ViZDoom `NODES`/`BLOCKMAP` auto-rebuild spike) could not run yet.
- Carried into phase 2:
  - Once Arun pushes `env/` to `dev` (and `uv sync` is run), execute `uv run pytest training/tests -q` and `uv run python validate.py` to confirm ViZDoom rebuilds `NODES`/`BLOCKMAP` on generated PWADs before opening the `phase 1: om` PR.

---

## Phase 2 — Map batches & randomisation

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 3:

---

## Phase 3 — Tier-4 gauntlet & map suite freeze

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 4:

---

## Phase 4 — Release

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Final numbers (generation perf, suite size):
