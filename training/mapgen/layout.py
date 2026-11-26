"""Map semantics on top of the maze: rooms, doors, key -> locked door -> exit.

Tier presets mirror the hidden evaluation suite (see docs/EVALUATION.md):
combat, exploration, progression, gauntlet, plus a `warmup` stage for training.

Phase 1-3 API: `generate_layout(tier, seed, *, key_color=None) -> Layout`, where
`Layout` is a plain description (grid, sectors, doors, things) consumed by `wad.write_wad`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from training.mapgen import maze
from training.mapgen.textures import (
    CEILING_HEIGHTS,
    KEY_COLORS,
    LIGHT_LEVELS,
    KeySpec,
    Theme,
    pick_key_spec,
    pick_theme,
)

TIERS = ("warmup", "combat", "exploration", "progression", "gauntlet")

# Standard DoomEdNum constants (vanilla Doom / Freedoom2)
THING_PLAYER_1 = 1
THING_BLUE_KEYCARD = 5
THING_YELLOW_KEYCARD = 6
THING_RED_KEYCARD = 13
THING_SHOTGUN = 2001
THING_AMMO_CLIP = 2007
THING_SHOTGUN_SHELLS = 2008
THING_STIMPACK = 2011
THING_MEDIKIT = 2012
THING_IMP = 3001
THING_ZOMBIEMAN = 3004
THING_SHOTGUNGUY = 9


@dataclass(frozen=True)
class SectorSpec:
    floor_height: int
    ceiling_height: int
    floor_tex: str
    ceiling_tex: str
    wall_tex: str
    light_level: int = 192
    is_door: bool = False


@dataclass(frozen=True)
class DoorSpec:
    sector_id: int
    row: int
    col: int
    locked: str | None = None  # None or "blue" | "yellow" | "red"


@dataclass(frozen=True)
class ThingSpec:
    x: int
    y: int
    angle: int
    thing_type: int
    role: str
    ambush: bool = False


@dataclass
class Layout:
    tier: str
    seed: int
    grid: np.ndarray  # int32 shape (H, W): -1 = wall, >= 0 = sector_id
    sectors: list[SectorSpec]
    doors: list[DoorSpec]
    exit_edge: tuple[int, int, str]  # (row, col, direction in N/S/E/W)
    things: list[ThingSpec]
    cell_size: int = 96
    meta: dict = field(default_factory=dict)

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        height = self.grid.shape[0]
        x = col * self.cell_size + self.cell_size // 2
        y = (height - 1 - row) * self.cell_size + self.cell_size // 2
        return x, y


@dataclass(frozen=True)
class _TierConfig:
    maze_size: tuple[int, int]
    complexity: float
    density: float
    n_rooms: int
    door_range: tuple[int, int]
    enemy_range: tuple[int, int]
    enemy_pool: tuple[int, ...]
    pickup_range: tuple[int, int]
    n_locks: int = 0  # 0 = open exit, 1 = single locked exit wing, 2 = two-stage gauntlet
    give_shotgun: bool = False
    ambush_ratio: float = 0.0
    scarce_pickups: bool = False


_TIER_CONFIGS: dict[str, _TierConfig] = {
    "warmup": _TierConfig(
        maze_size=(9, 9),
        complexity=0.45,
        density=0.45,
        n_rooms=2,
        door_range=(0, 1),
        enemy_range=(0, 1),
        enemy_pool=(THING_ZOMBIEMAN,),
        pickup_range=(1, 2),
        n_locks=0,
    ),
    "combat": _TierConfig(
        maze_size=(11, 11),
        complexity=0.40,
        density=0.40,
        n_rooms=3,
        door_range=(0, 1),
        enemy_range=(3, 5),
        enemy_pool=(THING_ZOMBIEMAN, THING_SHOTGUNGUY, THING_IMP),
        pickup_range=(2, 4),
        n_locks=0,
        give_shotgun=True,
    ),
    "exploration": _TierConfig(
        maze_size=(15, 15),
        complexity=0.80,
        density=0.80,
        n_rooms=4,
        door_range=(2, 4),
        enemy_range=(2, 4),
        enemy_pool=(THING_ZOMBIEMAN, THING_IMP),
        pickup_range=(2, 3),
        n_locks=0,
    ),
    "progression": _TierConfig(
        maze_size=(15, 15),
        complexity=0.75,
        density=0.75,
        n_rooms=4,
        door_range=(1, 3),
        enemy_range=(2, 4),
        enemy_pool=(THING_ZOMBIEMAN, THING_SHOTGUNGUY, THING_IMP),
        pickup_range=(2, 3),
        n_locks=1,
        give_shotgun=True,
    ),
    "gauntlet": _TierConfig(
        maze_size=(19, 19),
        complexity=0.85,
        density=0.85,
        n_rooms=5,
        door_range=(2, 4),
        enemy_range=(4, 6),  # plus dedicated wing ambush guards -> 7-10 total enemies
        enemy_pool=(THING_ZOMBIEMAN, THING_SHOTGUNGUY, THING_IMP),
        pickup_range=(1, 2),
        n_locks=2,
        give_shotgun=True,
        ambush_ratio=0.5,
        scarce_pickups=True,
    ),
}

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _bfs_distances(
    walkable: np.ndarray,
    start: tuple[int, int],
    blocked: set[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], int]:
    h, w = walkable.shape
    blocked = blocked or set()
    if not walkable[start] or start in blocked:
        return {}
    dist: dict[tuple[int, int], int] = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        d = dist[(r, c)]
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and walkable[nr, nc] and (nr, nc) not in blocked and (nr, nc) not in dist:
                dist[(nr, nc)] = d + 1
                queue.append((nr, nc))
    return dist


def _carve_corridor(walls: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> None:
    """Carve an L-shaped walkable corridor between cells `a` and `b` within interior bounds."""
    r, c = a
    tr, tc = b
    while r != tr:
        walls[r, c] = False
        r += 1 if tr > r else -1
    while c != tc:
        walls[r, c] = False
        c += 1 if tc > c else -1
    walls[tr, tc] = False


def _connect_all_walkable(walls: np.ndarray, start: tuple[int, int]) -> None:
    """Ensure every interior walkable cell in `walls` is reachable from `start` in O(H*W) per component."""
    h, w = walls.shape
    while True:
        reached = set(_bfs_distances(~walls, start))
        # Multi-source BFS through interior grid (including walls) from `reached` to nearest unreached walkable cell
        parent: dict[tuple[int, int], tuple[int, int] | None] = {p: None for p in reached}
        q = deque(reached)
        target: tuple[int, int] | None = None
        while q and target is None:
            r, c = q.popleft()
            for dr, dc in _DIRS:
                nr, nc = r + dr, c + dc
                if 1 <= nr < h - 1 and 1 <= nc < w - 1 and (nr, nc) not in parent:
                    parent[(nr, nc)] = (r, c)
                    if not walls[nr, nc]:
                        target = (nr, nc)
                        break
                    q.append((nr, nc))
        if target is None:
            return
        cur: tuple[int, int] | None = target
        while cur is not None and cur not in reached:
            walls[cur] = False
            cur = parent[cur]


def _is_choke_point(walls: np.ndarray, r: int, c: int, existing_doors: set[tuple[int, int]]) -> bool:
    """True iff `(r, c)` is a 1-cell doorway between two opposite walkable cells and two opposite walls."""
    h, w = walls.shape
    if not (1 <= r < h - 1 and 1 <= c < w - 1) or walls[r, c]:
        return False
    for dr, dc in _DIRS:
        if (r + dr, c + dc) in existing_doors:
            return False
    ew_open = (not walls[r, c - 1]) and (not walls[r, c + 1]) and walls[r - 1, c] and walls[r + 1, c]
    ns_open = (not walls[r - 1, c]) and (not walls[r + 1, c]) and walls[r, c - 1] and walls[r, c + 1]
    return ew_open or ns_open


def _facing_angle(walls: np.ndarray, r: int, c: int, rng: np.random.Generator) -> int:
    """Pick an angle facing an adjacent open cell (0=E, 90=N, 180=W, 270=S)."""
    candidates = [
        ang
        for dr, dc, ang in ((0, 1, 0), (-1, 0, 90), (0, -1, 180), (1, 0, 270))
        if not walls[r + dr, c + dc]
    ]
    if not candidates:
        return 0
    return int(candidates[int(rng.integers(0, len(candidates)))])


def _pick_exit_wall(walls: np.ndarray, cell: tuple[int, int]) -> tuple[int, int, str]:
    """Return `(row, col, direction)` for an adjacent wall on `cell`."""
    r, c = cell
    for dr, dc, label in ((0, 1, "E"), (-1, 0, "N"), (1, 0, "S"), (0, -1, "W")):
        if walls[r + dr, c + dc]:
            return (r, c, label)
    raise RuntimeError(f"Exit cell {cell} has no adjacent wall for exit switch")


@dataclass
class _WingAttachment:
    walls: np.ndarray
    room_rects: list[tuple[int, int, int, int]]
    spawn_cell: tuple[int, int]
    locked_door_cells: list[tuple[int, int]]
    connector_cell: tuple[int, int]
    wing_groups: list[set[tuple[int, int]]]
    exit_cell: tuple[int, int]
    exit_edge: tuple[int, int, str]
    main_bounds: tuple[int, int, int, int]
    wing_side: str
    key2_candidates: list[tuple[int, int]]
    ambush_spots: list[tuple[tuple[int, int], int]]  # (cell, facing_angle)


def _attach_locked_wings(
    main_walls: np.ndarray,
    room_rects: list[tuple[int, int, int, int]],
    spawn_cell: tuple[int, int],
    n_locks: int,
    rng: np.random.Generator,
) -> _WingAttachment:
    """Attach 1 (progression) or 2 chained (gauntlet) locked wings on a randomized side (N/S/E/W)."""
    assert n_locks in (1, 2)
    mh, mw = main_walls.shape
    side = ("E", "W", "N", "S")[int(rng.integers(0, 4))]

    # Stage lengths: Wing 1 (3x3 for 1 lock, 3x4 for 2 locks) + [door2 + Wing 2 (3x3)] + outer wall
    w1_len = 3 if n_locks == 1 else 4
    ext = (w1_len + 1) if n_locks == 1 else (w1_len + 1 + 3 + 1)  # 4 for 1-lock, 9 for 2-lock

    if side in ("E", "W"):
        mid = int(rng.integers(3, mh - 3))
        lo, hi = mid - 1, mid + 2
        walls = np.ones((mh, mw + ext), dtype=bool)
        if side == "E":
            walls[:, :mw] = main_walls
            main_bounds = (1, mh - 1, 1, mw - 1)
            door1 = (mid, mw - 1)
            conn = (mid, mw - 2)
            w1_cells = {(rr, cc) for rr in range(lo, hi) for cc in range(mw, mw + w1_len)}
            for rr, cc in w1_cells:
                walls[rr, cc] = False
            if n_locks == 1:
                wing_groups = [w1_cells]
                locked_doors = [door1]
                exit_cell = (mid, mw + w1_len - 1)
                exit_edge = (exit_cell[0], exit_cell[1], "E")
                key2_cands: list[tuple[int, int]] = []
                ambush = [((lo, mw + 1), 180), ((hi - 1, mw + 1), 180)]
            else:
                door2 = (mid, mw + w1_len)
                walls[door2] = False
                w2_start = mw + w1_len + 1
                w2_cells = {(rr, cc) for rr in range(lo, hi) for cc in range(w2_start, w2_start + 3)}
                for rr, cc in w2_cells:
                    walls[rr, cc] = False
                wing_groups = [w1_cells, w2_cells]
                locked_doors = [door1, door2]
                exit_cell = (mid, w2_start + 2)
                exit_edge = (exit_cell[0], exit_cell[1], "E")
                key2_cands = [(lo, mw + w1_len - 1), (hi - 1, mw + w1_len - 1), (lo, mw + w1_len - 2)]
                ambush = [
                    ((lo, mw + 1), 180),
                    ((hi - 1, mw + 1), 180),
                    ((lo, w2_start + 1), 180),
                    ((hi - 1, w2_start + 1), 180),
                ]
        else:  # "W"
            walls[:, ext:] = main_walls
            room_rects = [(r0, c0 + ext, r1, c1 + ext) for r0, c0, r1, c1 in room_rects]
            spawn_cell = (spawn_cell[0], spawn_cell[1] + ext)
            main_bounds = (1, mh - 1, ext + 1, mw + ext - 1)
            door1 = (mid, ext)
            conn = (mid, ext + 1)
            w1_cells = {(rr, cc) for rr in range(lo, hi) for cc in range(ext - w1_len, ext)}
            for rr, cc in w1_cells:
                walls[rr, cc] = False
            if n_locks == 1:
                wing_groups = [w1_cells]
                locked_doors = [door1]
                exit_cell = (mid, 1)
                exit_edge = (exit_cell[0], exit_cell[1], "W")
                key2_cands = []
                ambush = [((lo, ext - 2), 0), ((hi - 1, ext - 2), 0)]
            else:
                door2 = (mid, ext - w1_len - 1)
                walls[door2] = False
                w2_cells = {(rr, cc) for rr in range(lo, hi) for cc in range(1, 4)}
                for rr, cc in w2_cells:
                    walls[rr, cc] = False
                wing_groups = [w1_cells, w2_cells]
                locked_doors = [door1, door2]
                exit_cell = (mid, 1)
                exit_edge = (exit_cell[0], exit_cell[1], "W")
                key2_cands = [(lo, ext - w1_len), (hi - 1, ext - w1_len), (lo, ext - w1_len + 1)]
                ambush = [
                    ((lo, ext - 2), 0),
                    ((hi - 1, ext - 2), 0),
                    ((lo, 2), 0),
                    ((hi - 1, 2), 0),
                ]
    else:
        mid = int(rng.integers(3, mw - 3))
        lo, hi = mid - 1, mid + 2
        walls = np.ones((mh + ext, mw), dtype=bool)
        if side == "S":
            walls[:mh, :] = main_walls
            main_bounds = (1, mh - 1, 1, mw - 1)
            door1 = (mh - 1, mid)
            conn = (mh - 2, mid)
            w1_cells = {(rr, cc) for rr in range(mh, mh + w1_len) for cc in range(lo, hi)}
            for rr, cc in w1_cells:
                walls[rr, cc] = False
            if n_locks == 1:
                wing_groups = [w1_cells]
                locked_doors = [door1]
                exit_cell = (mh + w1_len - 1, mid)
                exit_edge = (exit_cell[0], exit_cell[1], "S")
                key2_cands = []
                ambush = [((mh + 1, lo), 90), ((mh + 1, hi - 1), 90)]
            else:
                door2 = (mh + w1_len, mid)
                walls[door2] = False
                w2_start = mh + w1_len + 1
                w2_cells = {(rr, cc) for rr in range(w2_start, w2_start + 3) for cc in range(lo, hi)}
                for rr, cc in w2_cells:
                    walls[rr, cc] = False
                wing_groups = [w1_cells, w2_cells]
                locked_doors = [door1, door2]
                exit_cell = (w2_start + 2, mid)
                exit_edge = (exit_cell[0], exit_cell[1], "S")
                key2_cands = [(mh + w1_len - 1, lo), (mh + w1_len - 1, hi - 1), (mh + w1_len - 2, lo)]
                ambush = [
                    ((mh + 1, lo), 90),
                    ((mh + 1, hi - 1), 90),
                    ((w2_start + 1, lo), 90),
                    ((w2_start + 1, hi - 1), 90),
                ]
        else:  # "N"
            walls[ext:, :] = main_walls
            room_rects = [(r0 + ext, c0, r1 + ext, c1) for r0, c0, r1, c1 in room_rects]
            spawn_cell = (spawn_cell[0] + ext, spawn_cell[1])
            main_bounds = (ext + 1, mh + ext - 1, 1, mw - 1)
            door1 = (ext, mid)
            conn = (ext + 1, mid)
            w1_cells = {(rr, cc) for rr in range(ext - w1_len, ext) for cc in range(lo, hi)}
            for rr, cc in w1_cells:
                walls[rr, cc] = False
            if n_locks == 1:
                wing_groups = [w1_cells]
                locked_doors = [door1]
                exit_cell = (1, mid)
                exit_edge = (exit_cell[0], exit_cell[1], "N")
                key2_cands = []
                ambush = [((ext - 2, lo), 270), ((ext - 2, hi - 1), 270)]
            else:
                door2 = (ext - w1_len - 1, mid)
                walls[door2] = False
                w2_cells = {(rr, cc) for rr in range(1, 4) for cc in range(lo, hi)}
                for rr, cc in w2_cells:
                    walls[rr, cc] = False
                wing_groups = [w1_cells, w2_cells]
                locked_doors = [door1, door2]
                exit_cell = (1, mid)
                exit_edge = (exit_cell[0], exit_cell[1], "N")
                key2_cands = [(ext - w1_len, lo), (ext - w1_len, hi - 1), (ext - w1_len + 1, lo)]
                ambush = [
                    ((ext - 2, lo), 270),
                    ((ext - 2, hi - 1), 270),
                    ((2, lo), 270),
                    ((2, hi - 1), 270),
                ]

    walls[door1] = False
    if walls[conn]:
        r_min, r_max, c_min, c_max = main_bounds
        walkable_main = [
            (r, c)
            for r in range(r_min, r_max)
            for c in range(c_min, c_max)
            if not walls[r, c]
        ]
        nearest = min(walkable_main, key=lambda p: abs(p[0] - conn[0]) + abs(p[1] - conn[1]))
        _carve_corridor(walls, conn, nearest)

    return _WingAttachment(
        walls=walls,
        room_rects=room_rects,
        spawn_cell=spawn_cell,
        locked_door_cells=locked_doors,
        connector_cell=conn,
        wing_groups=wing_groups,
        exit_cell=exit_cell,
        exit_edge=exit_edge,
        main_bounds=main_bounds,
        wing_side=side,
        key2_candidates=key2_cands,
        ambush_spots=ambush,
    )


def _pick_key_specs(rng: np.random.Generator, n_locks: int, key_color: str | None) -> list[KeySpec]:
    if n_locks <= 0:
        return []
    first = pick_key_spec(rng, color=key_color)
    if n_locks == 1:
        return [first]
    remaining = [c for c in KEY_COLORS if c != first.color]
    second_color = remaining[int(rng.integers(0, len(remaining)))]
    return [first, pick_key_spec(rng, color=second_color)]


def generate_layout(tier: str, seed: int, *, key_color: str | None = None) -> Layout:
    """Generate a procedural multi-sector Layout for the requested tier and seed."""
    if tier not in _TIER_CONFIGS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")

    cfg = _TIER_CONFIGS[tier]
    rng = np.random.default_rng(seed)
    theme: Theme = pick_theme(rng)
    base_ceiling = int(CEILING_HEIGHTS[int(rng.integers(0, len(CEILING_HEIGHTS)))])
    base_light = int(LIGHT_LEVELS[int(rng.integers(0, len(LIGHT_LEVELS)))])

    main_walls = maze.generate(
        cfg.maze_size,
        complexity=cfg.complexity,
        density=cfg.density,
        seed=seed,
    )
    mh, mw = main_walls.shape

    room_rects: list[tuple[int, int, int, int]] = []
    for _ in range(cfg.n_rooms):
        rh = int(rng.integers(2, 4))
        rw = int(rng.integers(2, 4))
        r0 = int(rng.integers(1, max(2, mh - rh)))
        c0 = int(rng.integers(1, max(2, mw - rw)))
        r1 = min(mh - 1, r0 + rh)
        c1 = min(mw - 1, c0 + rw)
        main_walls[r0:r1, c0:c1] = False
        room_rects.append((r0, c0, r1, c1))

    spawn_room = room_rects[int(rng.integers(0, len(room_rects)))]
    spawn_cell = (
        int(rng.integers(spawn_room[0], spawn_room[2])),
        int(rng.integers(spawn_room[1], spawn_room[3])),
    )
    _connect_all_walkable(main_walls, spawn_cell)

    key_specs = _pick_key_specs(rng, cfg.n_locks, key_color)
    wing: _WingAttachment | None = None
    if cfg.n_locks > 0:
        wing = _attach_locked_wings(main_walls, room_rects, spawn_cell, cfg.n_locks, rng)
        walls = wing.walls
        room_rects = wing.room_rects
        spawn_cell = wing.spawn_cell
        exit_cell = wing.exit_cell
        exit_edge = wing.exit_edge
        main_bounds = wing.main_bounds
        locked_door_cells = wing.locked_door_cells
        connector_cell = wing.connector_cell
        wing_side = wing.wing_side
    else:
        walls = main_walls
        main_bounds = (1, mh - 1, 1, mw - 1)
        dist_all = _bfs_distances(~walls, spawn_cell)
        candidates = [
            cell
            for cell, d in dist_all.items()
            if d > 0 and any(walls[cell[0] + dr, cell[1] + dc] for dr, dc in _DIRS)
        ]
        exit_cell = max(candidates, key=lambda cell: dist_all[cell])
        exit_edge = _pick_exit_wall(walls, exit_cell)
        locked_door_cells = []
        connector_cell = None
        wing_side = None

    h, w = walls.shape
    grid = np.full((h, w), -1, dtype=np.int32)
    sectors: list[SectorSpec] = []

    corridor_sid = len(sectors)
    sectors.append(
        SectorSpec(
            floor_height=0,
            ceiling_height=base_ceiling,
            floor_tex=theme.floor,
            ceiling_tex=theme.ceiling,
            wall_tex=theme.wall,
            light_level=base_light,
        )
    )
    grid[~walls] = corridor_sid

    for idx, (r0, c0, r1, c1) in enumerate(room_rects):
        sid = len(sectors)
        use_alt = (idx % 2) == 1
        room_ceiling = int(CEILING_HEIGHTS[int(rng.integers(0, len(CEILING_HEIGHTS)))])
        room_light = int(LIGHT_LEVELS[int(rng.integers(0, len(LIGHT_LEVELS)))])
        sectors.append(
            SectorSpec(
                floor_height=0,
                ceiling_height=room_ceiling,
                floor_tex=theme.alt_floor if use_alt else theme.floor,
                ceiling_tex=theme.ceiling,
                wall_tex=theme.alt_wall if use_alt else theme.wall,
                light_level=room_light,
            )
        )
        grid[r0:r1, c0:c1] = sid

    if wing is not None:
        for w_idx, w_cells in enumerate(wing.wing_groups):
            wing_sid = len(sectors)
            sectors.append(
                SectorSpec(
                    floor_height=0,
                    ceiling_height=base_ceiling,
                    floor_tex=theme.alt_floor if w_idx == 0 else theme.floor,
                    ceiling_tex=theme.ceiling,
                    wall_tex=theme.alt_wall if w_idx == 0 else theme.wall,
                    light_level=max(128, base_light - 16 * w_idx),
                )
            )
            for rr, cc in w_cells:
                grid[rr, cc] = wing_sid

    exit_sid = len(sectors)
    sectors.append(
        SectorSpec(
            floor_height=0,
            ceiling_height=128,
            floor_tex=theme.exit_floor,
            ceiling_tex=theme.ceiling,
            wall_tex=theme.exit_wall,
            light_level=208,
        )
    )
    grid[exit_cell] = exit_sid

    doors: list[DoorSpec] = []
    door_cells: set[tuple[int, int]] = set()
    forbidden_doors: set[tuple[int, int]] = {spawn_cell, exit_cell}
    for dr, dc in _DIRS:
        forbidden_doors.add((spawn_cell[0] + dr, spawn_cell[1] + dc))
        forbidden_doors.add((exit_cell[0] + dr, exit_cell[1] + dc))
    if connector_cell is not None:
        forbidden_doors.add(connector_cell)

    for ld_cell, kspec in zip(locked_door_cells, key_specs, strict=True):
        assert _is_choke_point(walls, ld_cell[0], ld_cell[1], door_cells)
        sid = len(sectors)
        sectors.append(
            SectorSpec(
                floor_height=0,
                ceiling_height=0,
                floor_tex="FLAT5_4",
                ceiling_tex=theme.ceiling,
                wall_tex=theme.door_track,
                light_level=192,
                is_door=True,
            )
        )
        grid[ld_cell] = sid
        doors.append(DoorSpec(sector_id=sid, row=ld_cell[0], col=ld_cell[1], locked=kspec.color))
        door_cells.add(ld_cell)

    r_min, r_max, c_min, c_max = main_bounds
    choke_candidates = [
        (r, c)
        for r in range(r_min, r_max)
        for c in range(c_min, c_max)
        if (r, c) not in forbidden_doors and _is_choke_point(walls, r, c, door_cells)
    ]
    rng.shuffle(choke_candidates)
    n_doors_target = int(rng.integers(cfg.door_range[0], cfg.door_range[1] + 1))
    n_normal_doors = 0
    for r, c in choke_candidates:
        if n_normal_doors >= n_doors_target:
            break
        if not _is_choke_point(walls, r, c, door_cells):
            continue
        sid = len(sectors)
        sectors.append(
            SectorSpec(
                floor_height=0,
                ceiling_height=0,
                floor_tex="FLAT5_4",
                ceiling_tex=theme.ceiling,
                wall_tex=theme.door_track,
                light_level=192,
                is_door=True,
            )
        )
        grid[r, c] = sid
        doors.append(DoorSpec(sector_id=sid, row=r, col=c, locked=None))
        door_cells.add((r, c))
        n_normal_doors += 1

    blocked_all_locked = set(locked_door_cells)
    dist_spawn_side = _bfs_distances(~walls, spawn_cell, blocked=blocked_all_locked)

    things: list[ThingSpec] = []
    occupied: set[tuple[int, int]] = {spawn_cell, exit_cell} | door_cells

    layout = Layout(
        tier=tier,
        seed=seed,
        grid=grid,
        sectors=sectors,
        doors=doors,
        exit_edge=exit_edge,
        things=things,
        meta={
            "spawn_cell": spawn_cell,
            "exit_cell": exit_cell,
            "locked_door_cell": locked_door_cells[0] if locked_door_cells else None,
            "locked_door_cells": locked_door_cells,
            "wing_side": wing_side,
            "key_color": key_specs[0].color if key_specs else None,
            "key_colors": [ks.color for ks in key_specs],
            "key_cells": [],
            "room_rects": room_rects,
        },
    )

    sx, sy = layout.cell_center(*spawn_cell)
    things.append(
        ThingSpec(
            x=sx,
            y=sy,
            angle=_facing_angle(walls, *spawn_cell, rng),
            thing_type=THING_PLAYER_1,
            role="player",
        )
    )

    # Place key 1 on spawn side of lock 1
    if key_specs:
        key1 = key_specs[0]
        key_candidates = [
            cell
            for cell, d in dist_spawn_side.items()
            if d >= 2 and cell not in occupied
        ]
        if not key_candidates:
            key_candidates = [cell for cell in dist_spawn_side if cell not in occupied]
        key_candidates.sort(key=lambda c: dist_spawn_side[c], reverse=True)
        top_k = max(1, min(4, len(key_candidates)))
        key1_cell = key_candidates[int(rng.integers(0, top_k))]
        kx, ky = layout.cell_center(*key1_cell)
        things.append(ThingSpec(x=kx, y=ky, angle=0, thing_type=key1.thing_type, role=f"{key1.color}_key"))
        occupied.add(key1_cell)
        layout.meta["key_cell"] = key1_cell
        layout.meta["key_cells"].append(key1_cell)

    # Place key 2 inside Wing 1 (between locked door 1 and locked door 2) for 2-lock gauntlet
    if len(key_specs) == 2 and wing is not None:
        key2 = key_specs[1]
        k2_pool = [c for c in wing.key2_candidates if c not in occupied]
        key2_cell = k2_pool[int(rng.integers(0, len(k2_pool)))]
        k2x, k2y = layout.cell_center(*key2_cell)
        things.append(ThingSpec(x=k2x, y=k2y, angle=0, thing_type=key2.thing_type, role=f"{key2.color}_key"))
        occupied.add(key2_cell)
        layout.meta["key_cells"].append(key2_cell)

    # Place wing ambush guards on gauntlet (and optional wing guard on progression)
    if wing is not None and cfg.n_locks == 2:
        ambush_pool = [item for item in wing.ambush_spots if item[0] not in occupied]
        rng.shuffle(ambush_pool)
        for cell, ang in ambush_pool[:3]:
            etype = int(cfg.enemy_pool[int(rng.integers(0, len(cfg.enemy_pool)))])
            ex, ey = layout.cell_center(*cell)
            things.append(ThingSpec(x=ex, y=ey, angle=ang, thing_type=etype, role="enemy", ambush=True))
            occupied.add(cell)

    # Place main-maze enemies at BFS distance >= 3 from spawn
    enemy_pool_cells = [
        cell
        for cell, d in dist_spawn_side.items()
        if d >= 3 and cell not in occupied
    ]
    rng.shuffle(enemy_pool_cells)
    n_enemies = int(rng.integers(cfg.enemy_range[0], cfg.enemy_range[1] + 1))
    for idx, cell in enumerate(enemy_pool_cells[:n_enemies]):
        etype = int(cfg.enemy_pool[int(rng.integers(0, len(cfg.enemy_pool)))])
        ex, ey = layout.cell_center(*cell)
        ang = int(rng.choice([0, 90, 180, 270]))
        is_ambush = bool(cfg.ambush_ratio > 0 and (idx / max(1, n_enemies)) < cfg.ambush_ratio)
        things.append(ThingSpec(x=ex, y=ey, angle=ang, thing_type=etype, role="enemy", ambush=is_ambush))
        occupied.add(cell)

    # Place weapon + pickups (scarcer on gauntlet)
    if cfg.give_shotgun:
        near_cells = [
            cell
            for cell, d in dist_spawn_side.items()
            if 1 <= d <= 3 and cell not in occupied
        ]
        if near_cells:
            wcell = near_cells[int(rng.integers(0, len(near_cells)))]
            wx, wy = layout.cell_center(*wcell)
            things.append(ThingSpec(x=wx, y=wy, angle=0, thing_type=THING_SHOTGUN, role="weapon"))
            occupied.add(wcell)

    pickup_pool_cells = [
        cell
        for cell, d in dist_spawn_side.items()
        if d >= 1 and cell not in occupied
    ]
    rng.shuffle(pickup_pool_cells)
    n_pickups = int(rng.integers(cfg.pickup_range[0], cfg.pickup_range[1] + 1))
    pickup_types = (
        (THING_STIMPACK, THING_SHOTGUN_SHELLS)
        if cfg.scarce_pickups
        else (THING_STIMPACK, THING_MEDIKIT, THING_AMMO_CLIP, THING_SHOTGUN_SHELLS)
    )
    for cell in pickup_pool_cells[:n_pickups]:
        ptype = int(pickup_types[int(rng.integers(0, len(pickup_types)))])
        px, py = layout.cell_center(*cell)
        role = "health" if ptype in (THING_STIMPACK, THING_MEDIKIT) else "ammo"
        things.append(ThingSpec(x=px, y=py, angle=0, thing_type=ptype, role=role))
        occupied.add(cell)

    return layout
