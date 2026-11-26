"""Map semantics on top of the maze: rooms, doors, key -> locked door -> exit.

Tier presets mirror the hidden evaluation suite (see docs/EVALUATION.md):
combat, exploration, progression, gauntlet, plus a `warmup` stage for training.

Phase 1-2 API: `generate_layout(tier, seed, *, key_color=None) -> Layout`, where
`Layout` is a plain description (grid, sectors, doors, things) consumed by `wad.write_wad`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from training.mapgen import maze
from training.mapgen.textures import (
    CEILING_HEIGHTS,
    LIGHT_LEVELS,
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
    locked_exit: bool
    give_shotgun: bool = False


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
        locked_exit=False,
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
        locked_exit=False,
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
        locked_exit=False,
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
        locked_exit=True,
        give_shotgun=True,
    ),
    "gauntlet": _TierConfig(
        maze_size=(19, 19),
        complexity=0.85,
        density=0.85,
        n_rooms=5,
        door_range=(2, 4),
        enemy_range=(5, 8),
        enemy_pool=(THING_ZOMBIEMAN, THING_SHOTGUNGUY, THING_IMP),
        pickup_range=(2, 3),
        locked_exit=True,
        give_shotgun=True,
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
    """Ensure every walkable cell in `walls` is reachable from `start`."""
    h, w = walls.shape
    while True:
        walkable = ~walls
        reached = set(_bfs_distances(walkable, start))
        unreached = [
            (r, c)
            for r in range(1, h - 1)
            for c in range(1, w - 1)
            if walkable[r, c] and (r, c) not in reached
        ]
        if not unreached:
            return
        best_pair = None
        best_d = 10**9
        reached_list = list(reached)
        for ur, uc in unreached:
            for rr, rc in reached_list:
                d = abs(ur - rr) + abs(uc - rc)
                if d < best_d:
                    best_d = d
                    best_pair = ((ur, uc), (rr, rc))
        assert best_pair is not None
        _carve_corridor(walls, best_pair[0], best_pair[1])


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


def _attach_locked_wing(
    main_walls: np.ndarray,
    room_rects: list[tuple[int, int, int, int]],
    spawn_cell: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    list[tuple[int, int, int, int]],
    tuple[int, int],
    tuple[int, int],
    tuple[int, int],
    set[tuple[int, int]],
    tuple[int, int],
    tuple[int, int, str],
    tuple[int, int, int, int],
    str,
]:
    """Attach a 3x3 locked exit wing on a randomized side (N/S/E/W) of `main_walls`."""
    mh, mw = main_walls.shape
    wing_w = 4
    side = ("E", "W", "N", "S")[int(rng.integers(0, 4))]
    exit_wing_cells: set[tuple[int, int]] = set()

    if side in ("E", "W"):
        r_mid = int(rng.integers(3, mh - 3))
        r_top, r_bot = r_mid - 1, r_mid + 2
        walls = np.ones((mh, mw + wing_w), dtype=bool)
        if side == "E":
            walls[:, :mw] = main_walls
            walls[r_top:r_bot, mw : mw + wing_w - 1] = False
            exit_wing_cells = {(rr, cc) for rr in range(r_top, r_bot) for cc in range(mw, mw + wing_w - 1)}
            locked_door_cell = (r_mid, mw - 1)
            connector_cell = (r_mid, mw - 2)
            exit_cell = (r_mid, mw + wing_w - 2)
            exit_edge = (exit_cell[0], exit_cell[1], "E")
            main_bounds = (1, mh - 1, 1, mw - 1)
        else:
            walls[:, wing_w:] = main_walls
            room_rects = [(r0, c0 + wing_w, r1, c1 + wing_w) for r0, c0, r1, c1 in room_rects]
            spawn_cell = (spawn_cell[0], spawn_cell[1] + wing_w)
            walls[r_top:r_bot, 1:wing_w] = False
            exit_wing_cells = {(rr, cc) for rr in range(r_top, r_bot) for cc in range(1, wing_w)}
            locked_door_cell = (r_mid, wing_w)
            connector_cell = (r_mid, wing_w + 1)
            exit_cell = (r_mid, 1)
            exit_edge = (exit_cell[0], exit_cell[1], "W")
            main_bounds = (1, mh - 1, wing_w + 1, mw + wing_w - 1)
    else:
        c_mid = int(rng.integers(3, mw - 3))
        c_left, c_right = c_mid - 1, c_mid + 2
        walls = np.ones((mh + wing_w, mw), dtype=bool)
        if side == "S":
            walls[:mh, :] = main_walls
            walls[mh : mh + wing_w - 1, c_left:c_right] = False
            exit_wing_cells = {(rr, cc) for rr in range(mh, mh + wing_w - 1) for cc in range(c_left, c_right)}
            locked_door_cell = (mh - 1, c_mid)
            connector_cell = (mh - 2, c_mid)
            exit_cell = (mh + wing_w - 2, c_mid)
            exit_edge = (exit_cell[0], exit_cell[1], "S")
            main_bounds = (1, mh - 1, 1, mw - 1)
        else:
            walls[wing_w:, :] = main_walls
            room_rects = [(r0 + wing_w, c0, r1 + wing_w, c1) for r0, c0, r1, c1 in room_rects]
            spawn_cell = (spawn_cell[0] + wing_w, spawn_cell[1])
            walls[1:wing_w, c_left:c_right] = False
            exit_wing_cells = {(rr, cc) for rr in range(1, wing_w) for cc in range(c_left, c_right)}
            locked_door_cell = (wing_w, c_mid)
            connector_cell = (wing_w + 1, c_mid)
            exit_cell = (1, c_mid)
            exit_edge = (exit_cell[0], exit_cell[1], "N")
            main_bounds = (wing_w + 1, mh + wing_w - 1, 1, mw - 1)

    walls[locked_door_cell] = False
    if walls[connector_cell]:
        r_min, r_max, c_min, c_max = main_bounds
        walkable_main = [
            (r, c)
            for r in range(r_min, r_max)
            for c in range(c_min, c_max)
            if not walls[r, c]
        ]
        nearest = min(
            walkable_main,
            key=lambda p: abs(p[0] - connector_cell[0]) + abs(p[1] - connector_cell[1]),
        )
        _carve_corridor(walls, connector_cell, nearest)

    return (
        walls,
        room_rects,
        spawn_cell,
        locked_door_cell,
        connector_cell,
        exit_wing_cells,
        exit_cell,
        exit_edge,
        main_bounds,
        side,
    )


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

    # Carve rectangular rooms inside the main maze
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

    # Randomize spawn room and cell inside that room
    spawn_room = room_rects[int(rng.integers(0, len(room_rects)))]
    spawn_cell = (
        int(rng.integers(spawn_room[0], spawn_room[2])),
        int(rng.integers(spawn_room[1], spawn_room[3])),
    )
    _connect_all_walkable(main_walls, spawn_cell)

    locked_door_cell: tuple[int, int] | None = None
    connector_cell: tuple[int, int] | None = None
    exit_wing_cells: set[tuple[int, int]] = set()
    wing_side: str | None = None
    key_spec = pick_key_spec(rng, color=key_color) if cfg.locked_exit else None

    if cfg.locked_exit:
        (
            walls,
            room_rects,
            spawn_cell,
            locked_door_cell,
            connector_cell,
            exit_wing_cells,
            exit_cell,
            exit_edge,
            main_bounds,
            wing_side,
        ) = _attach_locked_wing(main_walls, room_rects, spawn_cell, rng)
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

    h, w = walls.shape
    grid = np.full((h, w), -1, dtype=np.int32)
    sectors: list[SectorSpec] = []

    # Sector 0: corridors / default walkable space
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

    # Room sectors with randomized per-room ceiling heights and light levels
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

    if exit_wing_cells:
        wing_sid = len(sectors)
        sectors.append(
            SectorSpec(
                floor_height=0,
                ceiling_height=base_ceiling,
                floor_tex=theme.alt_floor,
                ceiling_tex=theme.ceiling,
                wall_tex=theme.alt_wall,
                light_level=base_light,
            )
        )
        for rr, cc in exit_wing_cells:
            grid[rr, cc] = wing_sid

    # Dedicated exit alcove sector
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

    # Doors: locked door first (if any), then normal doors on valid choke points
    doors: list[DoorSpec] = []
    door_cells: set[tuple[int, int]] = set()
    forbidden_doors: set[tuple[int, int]] = {spawn_cell, exit_cell}
    for dr, dc in _DIRS:
        forbidden_doors.add((spawn_cell[0] + dr, spawn_cell[1] + dc))
        forbidden_doors.add((exit_cell[0] + dr, exit_cell[1] + dc))
    if connector_cell is not None:
        forbidden_doors.add(connector_cell)

    if locked_door_cell is not None and key_spec is not None:
        assert _is_choke_point(walls, locked_door_cell[0], locked_door_cell[1], door_cells)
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
        grid[locked_door_cell] = sid
        doors.append(
            DoorSpec(
                sector_id=sid,
                row=locked_door_cell[0],
                col=locked_door_cell[1],
                locked=key_spec.color,
            )
        )
        door_cells.add(locked_door_cell)

    r_min, r_max, c_min, c_max = main_bounds
    choke_candidates = [
        (r, c)
        for r in range(r_min, r_max)
        for c in range(c_min, c_max)
        if (r, c) not in forbidden_doors and _is_choke_point(walls, r, c, door_cells)
    ]
    rng.shuffle(choke_candidates)
    n_doors_target = int(rng.integers(cfg.door_range[0], cfg.door_range[1] + 1))
    for r, c in choke_candidates:
        if len(doors) - (1 if locked_door_cell else 0) >= n_doors_target:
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

    blocked_for_key = {locked_door_cell} if locked_door_cell is not None else set()
    dist_spawn_side = _bfs_distances(~walls, spawn_cell, blocked=blocked_for_key)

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
            "locked_door_cell": locked_door_cell,
            "wing_side": wing_side,
            "key_color": key_spec.color if key_spec is not None else None,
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

    # Place keycard on spawn side of locked door (in farthest quartile to vary exact placement)
    if cfg.locked_exit and key_spec is not None:
        key_candidates = [
            cell
            for cell, d in dist_spawn_side.items()
            if d >= 2 and cell not in occupied
        ]
        if not key_candidates:
            key_candidates = [cell for cell in dist_spawn_side if cell not in occupied]
        key_candidates.sort(key=lambda c: dist_spawn_side[c], reverse=True)
        top_k = max(1, min(4, len(key_candidates)))
        key_cell = key_candidates[int(rng.integers(0, top_k))]
        kx, ky = layout.cell_center(*key_cell)
        things.append(
            ThingSpec(
                x=kx,
                y=ky,
                angle=0,
                thing_type=key_spec.thing_type,
                role=f"{key_spec.color}_key",
            )
        )
        occupied.add(key_cell)
        layout.meta["key_cell"] = key_cell

    # Place enemies at BFS distance >= 3 from spawn
    enemy_pool_cells = [
        cell
        for cell, d in _bfs_distances(~walls, spawn_cell).items()
        if d >= 3 and cell not in occupied
    ]
    rng.shuffle(enemy_pool_cells)
    n_enemies = int(rng.integers(cfg.enemy_range[0], cfg.enemy_range[1] + 1))
    for cell in enemy_pool_cells[:n_enemies]:
        etype = int(cfg.enemy_pool[int(rng.integers(0, len(cfg.enemy_pool)))])
        ex, ey = layout.cell_center(*cell)
        ang = int(rng.choice([0, 90, 180, 270]))
        things.append(ThingSpec(x=ex, y=ey, angle=ang, thing_type=etype, role="enemy"))
        occupied.add(cell)

    # Place weapon + pickups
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
    pickup_types = (THING_STIMPACK, THING_MEDIKIT, THING_AMMO_CLIP, THING_SHOTGUN_SHELLS)
    for cell in pickup_pool_cells[:n_pickups]:
        ptype = int(pickup_types[int(rng.integers(0, len(pickup_types)))])
        px, py = layout.cell_center(*cell)
        role = "health" if ptype in (THING_STIMPACK, THING_MEDIKIT) else "ammo"
        things.append(ThingSpec(x=px, y=py, angle=0, thing_type=ptype, role=role))
        occupied.add(cell)

    return layout
