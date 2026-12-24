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
- Synced `om` onto `origin/dev` (`db16473`, containing all four merged Phase 1 PRs).
- Expanded domain randomisation in `training/mapgen/textures.py`, `layout.py`, and `wad.py`:
  - Added `KEY_SPECS` / `pick_key_spec` supporting all 3 keycard colors (`blue`: thing `5` / special `26` / `DOORBLU`, `yellow`: thing `6` / special `27` / `DOORYEL`, `red`: thing `13` / special `28` / `DOORRED`).
  - Added 6 Freedoom2-verified `Theme` palettes plus per-sector randomized `CEILING_HEIGHTS` (`112`–`160`) and `LIGHT_LEVELS` (`144`–`224`).
  - Randomized spawn room, spawn cell, spawn orientation, keycard placement within top-distance candidates, and locked exit wing side (`N`/`S`/`E`/`W` via `_attach_locked_wing`) on `progression` and `gauntlet`.
- Implemented `training/mapgen/batch.py` (`generate_batch`, `generate_eval_suite`, `HELD_OUT_SEEDS`, `MapRecord`, CLI `python -m training.mapgen.batch`):
  - Generates 500-map training batches (`100` per tier) with `manifest.json` using `spawn` multiprocessing workers when `workers > 1` (Windows/macOS/Linux safe).
  - Defines fixed held-out `HELD_OUT_SEEDS` starting at `EVAL_SEED_BASE = 1_000_000` and rejects colliding training seeds.
- Updated `training/mapgen/__init__.py` with lazy PEP 562 `__getattr__` exports for `batch` symbols so `python -m training.mapgen.batch` runs without `runpy` warnings.
- Audited `training/` for platform hazards (`os.fork`, `/proc/`, `sched_setaffinity`, `resource`): zero code hazards found; `training/train.py --dry-run` (`SubprocessVecEnv` via `spawn`) passed on macOS (`arm64`, `1480.9 sps`).
- Expanded `training/tests/test_mapgen.py` with tests for all 3 key colors, 4-direction locked wings, theme/lighting/ceiling variation, multiprocessing batch generation, and held-out seed disjointness.

**Phase report**
- Done: 500-map batch generator + `manifest.json`, held-out evaluation seed suite (`HELD_OUT_SEEDS`), full domain randomisation (themes, lighting, ceilings, spawns, 3 keycard colors, 4-side locked wings), and macOS/cross-platform verification of training entry points.
- Verified by:
  - All `training/tests/test_mapgen.py` direct tests (`test_maze_generate_deterministic_and_bounded`, 25 `test_all_tiers_generate_valid_solvable_layouts` cases, 5 `test_write_wad_binary_structure` cases, `test_domain_randomisation_keys_wings_and_themes`, `test_batch_and_held_out_eval_suite`) passed via `python3`.
  - `python3 -m training.mapgen.batch --out-dir training/maps/train --count 500 --workers 4`: 500 maps (`100`/tier, max `13` sectors) + `manifest.json` in `0.81s`, zero warnings.
  - `python3 -m training.mapgen.batch --eval-suite --out-dir training/maps/eval --seeds-per-tier 10`: 50 held-out maps (`10`/tier) + `manifest.json` in `0.30s`, zero warnings.
  - `training.train.discover_maps` discovered `500` train WADs and `50` eval WADs; `python3 training/train.py --dry-run --num-envs 2 --total-steps 32 --episode-ticks 40` exited `0` on macOS.
- Blocked / risks:
  - `env/` (`doom-env`) is still missing from the repository checkout on GitHub (`git ls-files` has no `env/` files), and `uv`/`pytest`/`vizdoom` are not installed locally, so live `doom_env` loading (`test_tier3_map_loads_and_exposes_semantics`) and `validate.py` remain unrun locally.
- Carried into phase 3:
  - Tier-4 `gauntlet` enhancements (ambushes, multi-lock progression, scarce resources), generation perf check, and map-suite freeze.

---

## Phase 3 — Tier-4 gauntlet & map suite freeze

**Log**
- Rebased `om` onto `origin/dev` (`bc5b8b6`, containing all Phase 2 PRs).
- Implemented Tier-4 `gauntlet` enhancements in `training/mapgen/layout.py` and `wad.py`:
  - **Multi-lock progression** (`_attach_locked_wings` with `n_locks=2`): two chained wings on a randomized border (`N`/`S`/`E`/`W`) with two distinct keycard colors (`key1` in main maze -> `locked_door_1` -> Wing 1 containing `key2` -> `locked_door_2` -> Wing 2 exit chamber).
  - **Ambushes**: added `ambush: bool = False` on `ThingSpec` mapped to Doom `THING_FLAG_AMBUSH = 0x0008` in `wad.py`, placing ambush guards flanking Wing 1/Wing 2 entrances and in main-maze ambush spots (`min_ambush = 5` across 100 gauntlets).
  - **Scarce resources**: `gauntlet` caps non-weapon health/ammo pickups (`1`–`2`) while keeping `6`+ enemies.
- Optimized generation performance:
  - Replaced quadratic component-connection loop in `_connect_all_walkable` with $O(H \cdot W)$ multi-source BFS.
  - Pre-allocated `bytearray` lump buffers with compiled `struct.Struct` + `@lru_cache` `_pack_name` in `wad.py`.
- Implemented frozen suite & integrity verification in `training/mapgen/batch.py` (`FROZEN_SUITE_VERSION = "phase3-v1"`):
  - Added per-WAD `sha256` checksums, `key_colors`, and `ambush_enemies` to `MapRecord` and `manifest.json` (`schema_version = 2`).
  - Added `generate_frozen_suite`, `verify_manifest`, and CLI flags `--freeze-suite` and `--verify`.
- Expanded `training/tests/test_mapgen.py` with 2-stage gauntlet BFS lock-order checks, binary `THING_FLAG_AMBUSH` checks, and `verify_manifest` tamper-detection tests.

**Phase report**
- Done: Tier-4 multi-lock/ambush/scarce `gauntlet` generator, $O(H \cdot W)$ connector + `bytearray`/`Struct` WAD serialization optimization, and SHA-256 frozen map suite (`phase3-v1`).
- Verified by:
  - All `training/tests/test_mapgen.py` direct tests (`test_maze_generate_deterministic_and_bounded`, 25 `test_all_tiers_generate_valid_solvable_layouts` cases, 5 `test_write_wad_binary_structure` cases, `test_domain_randomisation_keys_wings_and_themes`, `test_batch_and_held_out_eval_suite`, `test_frozen_suite_and_sha256_verification`) passed via `python3`.
  - `python3 -m training.mapgen.batch --freeze-suite --out-dir training/maps/frozen --count 500 --seeds-per-tier 10 --workers 4`: generated `550` maps (`500` train + `50` eval) + SHA-256 manifests in `0.86s` (`643 maps/s`); `gauntlet` (100 maps): max `15` sectors, `2` locked doors each, `min_ambush = 5`, `max_pickups = 3`.
  - `--verify` passed on both `train/manifest.json` and `eval/manifest.json` (`{"ok": true, "errors": []}`).
- Blocked / risks:
  - `env/` (`doom-env`) is still absent from the repository checkout, and `uv`/`pytest`/`vizdoom` are not installed locally, so live `doom_env` testing and `validate.py` remain unrun locally.
- Carried into phase 4:
  - Final map suite freeze/regeneration docs in `notes/om.md` / `training/mapgen/` README if needed for release.

---

## Phase 4 — Release

**Log**
- Verified `om` is synced with `origin/dev` (`fb0e3b5`, containing all Phase 3 PRs: `#23 om`, `#25 krish`, `#27 arun`, `#29 yash`).
- Audited all `training/` and `submission/` Python files (including Phase 3 additions `curriculum.py`, `intrinsic.py`, `evaluate.py`, `export.py`) for cross-platform safety (`os.fork`, `get_context("fork")`, `/proc/`, `sched_setaffinity`, `resource`, unconditional `.cuda()`): zero code hazards found.
- Added `training/mapgen/README.md` documenting all modules, tier specifications, deterministic seed-split guarantees (`0..499` train vs `EVAL_SEED_BASE = 1_000_000`), exact frozen suite regeneration + SHA-256 verification commands, and cross-platform guarantees.
- Added `test_frozen_suite_reproducibility` in `training/tests/test_mapgen.py` verifying sequential (`workers=1`) vs `spawn`-parallel (`workers=2`) frozen-suite generation produces byte-for-byte identical WAD SHA-256 checksums.
- Generated and verified the full `phase3-v1` frozen suite (`500` train + `50` held-out eval maps) under gitignored `training/maps/frozen/`.

**Phase report**
- Done: Final frozen map suite verification, `training/mapgen/README.md` regeneration & usage documentation, `test_frozen_suite_reproducibility`, and full cross-platform compatibility audit across `training/` and `submission/`.
- Verified by:
  - Direct `training/tests/test_mapgen.py` suite (35/35 checks including `test_frozen_suite_reproducibility`) passed via `python3`.
  - `python3 -m training.mapgen.batch --freeze-suite --out-dir training/maps/frozen --count 500 --seeds-per-tier 10 --workers 4` + `--verify` on both manifests: `{"ok": true, "errors": []}`.
  - Cross-platform regex scan across `training/` and `submission/`: zero code hazards.
- Blocked / risks:
  - `env/` (`doom-env`) is absent from the GitHub checkout and `uv`/`pytest`/`vizdoom`/`docker` are not installed on this local Mac, so `validate.py --docker` and live `doom_env` tests must run on Arun's release host / Docker environment before `dev -> master`.
- Final numbers (generation perf, suite size):
  - **Suite size:** `550` WADs (`500` train + `50` held-out eval), `5.44 MB` (`5,705,098` bytes) on disk (gitignored; regenerable deterministically), max `15` sectors per map (limit `2,048`).
  - **Generation perf:** `1.06s` total (`517 maps/s` across 4 `spawn` workers including SHA-256 manifest hashing).
