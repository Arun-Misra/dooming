# Procedural Map Generator (`training/mapgen`)

Vanilla Doom-format multi-sector PWAD generator for training and held-out evaluation across all five curriculum tiers. No ACS scripts, no engine mods, and no `NODES`/`BLOCKMAP` lumps (rebuilt at load time).

## Modules

| File | Responsibility |
| --- | --- |
| `maze.py` | MIT-licensed port of Microsoft MazeExplorer `Maze.create_maze` (`generate(size, *, complexity, density, seed)`). |
| `textures.py` | Freedoom2-verified texture/flat `Theme` palettes, `CEILING_HEIGHTS`, `LIGHT_LEVELS`, and `KEY_SPECS` (`blue`, `yellow`, `red`). |
| `layout.py` | Room carving, $O(H \cdot W)$ multi-source BFS connectivity, choke-point doors, domain randomisation, and Tier-4 multi-lock/ambush `gauntlet` layouts (`generate_layout(tier, seed)`). |
| `wad.py` | Pure-Python Doom-format PWAD writer (`write_wad(layout, path, map_name="MAP01")`) emitting `THINGS`, `LINEDEFS`, `SIDEDEFS`, `VERTEXES`, and `SECTORS` (specials `1`, `26`/`27`/`28`, `11`; `THING_FLAG_AMBUSH = 0x0008`). |
| `batch.py` | Deterministic batch generation, disjoint held-out evaluation seeds (`HELD_OUT_SEEDS`), frozen suite generation (`FROZEN_SUITE_VERSION = "phase3-v1"`), and SHA-256 manifest verification. |

## Curriculum Tiers

| Tier | Grid | Doors | Locks | Enemies / Ambush | Pickups |
| --- | --- | --- | --- | --- | --- |
| `warmup` | 9×9 | 0–1 normal | 0 | 0–1 zombieman | 1–2 |
| `combat` | 11×11 | 0–1 normal | 0 | 3–5 mixed | shotgun + 2–4 |
| `exploration` | 15×15 | 2–4 normal | 0 | 2–4 mixed | 2–3 |
| `progression` | 15×15 + 4-col/row wing | 1–3 normal | 1 (`N`/`S`/`E`/`W`, random color) | 2–4 mixed | shotgun + 2–3 |
| `gauntlet` | 19×19 + 9-col/row chained wings | 2–4 normal | 2 distinct keys (`key1 -> wing1 -> key2 -> wing2 -> exit`) | 4–6 main + up to 3 wing guards (`>= 50%` ambush) | shotgun + 1–2 (scarce) |

## Regenerating the Frozen Map Suite

Generated `.wad` files live under `training/maps/` (gitignored so repo size stays small) and are 100% deterministic from seed + tier.

```bash
# Regenerate the full frozen Phase 3/4 suite (500 train + 50 held-out eval maps)
uv run python -m training.mapgen.batch \
    --freeze-suite \
    --out-dir training/maps/frozen \
    --count 500 \
    --seeds-per-tier 10 \
    --workers 4

# Verify every generated WAD against its recorded SHA-256 checksum
uv run python -m training.mapgen.batch --verify training/maps/frozen/train/manifest.json
uv run python -m training.mapgen.batch --verify training/maps/frozen/eval/manifest.json
```

### Seed Split Guarantee
- **Training seeds:** `0 .. 499` (100 maps per tier in the default 500-map batch).
- **Held-out evaluation seeds:** `HELD_OUT_SEEDS` starting at `EVAL_SEED_BASE = 1_000_000` (`1_000_000 + tier_idx * 10_000 + 0..9`). `generate_batch` raises `ValueError` if a training seed collides with any held-out seed.

### Training & Evaluation Usage

```bash
# Train using the frozen training map directory
uv run python training/train.py --map-dir training/maps/frozen/train

# Or let train.py generate per-tier maps directly with curriculum mixing
uv run python training/train.py --curriculum --curiosity

# Run per-tier evaluation
uv run python -m training.doomrl.evaluate --variant random --variant policy=agent:submission/weights
```

## Cross-Platform Notes
- Uses `pathlib.Path` and `multiprocessing.get_context("spawn")` strictly (no `os.fork`, no `/proc/`, no `sched_setaffinity`, no `resource`).
- Engine-dependent tests in `training/tests/test_mapgen.py` use `pytest.importorskip("vizdoom")` / `pytest.importorskip("doom_env")` so layout and binary PWAD tests always run even on hosts without ViZDoom.
