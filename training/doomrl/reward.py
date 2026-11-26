"""Privileged-state reward shaping for DOOM training.

Training-only module: uses ``env.privileged_state()`` alongside the observation
and step info dicts. Never imported by ``submission/``.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Vitals indices from docs/CONTRACT.md §2.1:
# 0 = health, 8..13 = key_blue_card .. key_red_skull
_HEALTH_IDX = 0
_KEY_SLICE = slice(8, 14)


@dataclass(slots=True)
class RewardConfig:
    """Weights and parameters for dense Phase 1-3 reward shaping."""

    exit_reward: float = 20.0
    exit_health_bonus: float = 2.0
    exit_time_bonus: float = 4.0
    death_penalty: float = -8.0
    key_reward: float = 3.0
    door_reward: float = 0.5
    locked_door_reward: float = 3.0
    kill_reward: float = 2.5
    pickup_reward: float = 0.1
    survival_reward: float = 0.0  # no free survival; step penalty must punish camping
    use_reward: float = 0.05
    wall_use_reward: float = 0.01
    wall_use_cap: float = 0.5
    weapon_close_reward: float = 0.02
    weapon_close_penalty: float = -0.02
    weapon_switch_reward: float = 0.03
    weapon_switch_cap: float = 0.1
    wasted_shot_penalty: float = -0.05
    damage_taken_scale: float = -0.03
    exploration_reward: float = 0.06
    exploration_cell_size: float = 96.0
    exploration_cap: float = 5.0
    step_penalty: float = -0.003
    door_ceiling_delta: float = 16.0
    # Training-only potential shaping towards the next key / exit. The field is
    # built from the generated layout and is never part of the agent observation.
    exit_potential_scale: float = 0.0
    exit_potential_gamma: float = 0.995


def _extract_xy(priv_state: dict[str, Any] | None) -> tuple[float, float] | None:
    if not priv_state:
        return None
    if "x" in priv_state and "y" in priv_state:
        return float(priv_state["x"]), float(priv_state["y"])
    return None


def _extract_keys(obs: dict[str, Any]) -> np.ndarray:
    vitals = np.asarray(obs["vitals"], dtype=np.float32)
    return vitals[_KEY_SLICE] > 0.5


def _extract_health(obs: dict[str, Any], priv_state: dict[str, Any] | None) -> float:
    if priv_state and "health" in priv_state:
        return float(priv_state["health"])
    return float(obs["vitals"][_HEALTH_IDX])


def _first_present(mapping: dict[str, Any] | None, keys: tuple[str, ...]) -> float | None:
    if not mapping:
        return None
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return float(mapping[k])
    return None


@dataclass(slots=True)
class _PotentialField:
    """BFS distance-to-target field for one generated map (training only)."""

    target: int  # -1 = exit, 0..5 = key index
    dist: np.ndarray  # (H, W) float32, inf where unreachable
    max_dist: float


_KEY_INDEX = {
    "blue": 0,
    "yellow": 1,
    "red": 2,
    "blue_skull": 3,
    "yellow_skull": 4,
    "red_skull": 5,
}


def _bfs_distance(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """4-neighbour BFS over passable (>= 0) cells; walls are -1."""
    h, w = grid.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    r0, c0 = int(start[0]), int(start[1])
    if not (0 <= r0 < h and 0 <= c0 < w) or int(grid[r0, c0]) < 0:
        return dist
    dist[r0, c0] = 0.0
    q: deque[tuple[int, int]] = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1.0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and int(grid[nr, nc]) >= 0 and not np.isfinite(dist[nr, nc]):
                dist[nr, nc] = nd
                q.append((nr, nc))
    return dist


def _field_from_grid(grid: np.ndarray, cell: tuple[int, int], target: int) -> _PotentialField:
    dist = _bfs_distance(grid, cell)
    finite = dist[np.isfinite(dist)]
    max_dist = float(finite.max()) if finite.size else 1.0
    return _PotentialField(target=target, dist=dist, max_dist=max(1.0, max_dist))


def build_potential_fields(wad_path: str) -> tuple[list[_PotentialField], int, int] | None:
    """Build exit/key BFS fields for a generated training WAD.

    The layout is reconstructed deterministically from the manifest's tier/seed;
    this is training-only privileged data and is never passed to the agent.
    """
    path = Path(wad_path)
    if not path.is_absolute():
        path = path.resolve()
    manifest_path = path.parent.parent / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    record = None
    for rec in data.get("maps", []):
        rec_path = Path(rec.get("wad_path", ""))
        if not rec_path.is_absolute():
            rec_path = manifest_path.parent / rec_path
        if rec_path.resolve() == path:
            record = rec
            break
    if record is None or "tier" not in record or "seed" not in record:
        return None
    try:
        from training.mapgen import generate_layout

        layout = generate_layout(str(record["tier"]), int(record["seed"]))
    except Exception:
        return None
    grid = np.asarray(layout.grid)
    h, _ = grid.shape
    fields: list[_PotentialField] = []
    er, ec, _ = layout.exit_edge
    fields.append(_field_from_grid(grid, (er, ec), -1))
    for thing in layout.things:
        role = str(getattr(thing, "role", ""))
        if not role.endswith("_key"):
            continue
        idx = _KEY_INDEX.get(role[:-4])
        if idx is None:
            continue
        row = h - 1 - int(float(thing.y) // layout.cell_size)
        col = int(float(thing.x) // layout.cell_size)
        fields.append(_field_from_grid(grid, (row, col), idx))
    return fields, int(layout.cell_size), int(h)


class RewardShaper:
    """Computes dense, stateful episode rewards from observations and privileged state."""

    def __init__(self, config: RewardConfig | None = None, *, max_steps: int | None = None) -> None:
        self.config = config or RewardConfig()
        self.max_steps = max_steps

        self._step_count = 0
        self._death_penalized = False
        self._exit_awarded = False
        self._visited_cells: set[tuple[int, int]] = set()
        self._prev_keys = np.zeros(6, dtype=bool)
        self._prev_health = 100.0
        self._prev_kills = 0.0
        self._prev_items = 0.0
        self._prev_damage_taken = 0.0
        self._explore_episode = 0.0
        self._wall_use_episode = 0.0
        self._weapon_switch_episode = 0.0
        self._prev_weapon: int | None = None
        self._prev_xy: tuple[float, float] | None = None
        self._last_moved = True
        self._init_sector_ceiling: np.ndarray | None = None
        self._opened_ceiling_sectors: set[int] = set()
        self._door_lock_warned = False
        self._potential_fields: list[_PotentialField] | None = None
        self._potential_cell_size = 96
        self._potential_height = 0
        self._prev_phi: float | None = None
        self._potential_target: int | None = None

    def reset(
        self,
        obs: dict[str, Any],
        priv_state: dict[str, Any] | None = None,
        *,
        keep_exploration: bool = False,
    ) -> None:
        """Reset per-episode trackers from the initial observation and privileged state.

        ``keep_exploration`` keeps the unique-cell set across episodes on the same
        WAD, so standing on the same map for several episodes does not pay the same
        exploration bonus again.
        """
        self._step_count = 0
        self._death_penalized = False
        self._exit_awarded = False
        if not keep_exploration:
            self._visited_cells.clear()
        self._opened_ceiling_sectors.clear()
        self._wall_use_episode = 0.0
        self._last_moved = True

        self._prev_xy = _extract_xy(priv_state)
        if self._prev_xy is not None:
            self._visited_cells.add(self._to_cell(self._prev_xy))

        self._prev_keys = _extract_keys(obs)
        self._prev_weapon = int(np.asarray(obs["vitals"])[2])
        self._weapon_switch_episode = 0.0
        self._prev_health = _extract_health(obs, priv_state)
        self._prev_kills = _first_present(priv_state, ("kills",)) or 0.0
        self._prev_damage_taken = _first_present(priv_state, ("damage_taken",)) or 0.0

        ceilings = priv_state.get("sector_ceiling") if priv_state else None
        self._init_sector_ceiling = (
            np.asarray(ceilings, dtype=np.float32).copy() if ceilings is not None else None
        )
        self._prev_phi, self._potential_target = self._potential_value(obs, priv_state)

    def set_potential_fields(
        self,
        fields: list[_PotentialField] | None,
        cell_size: int,
        height: int,
    ) -> None:
        """Attach a training-only exit/key BFS potential to the next episodes."""
        self._potential_fields = fields
        self._potential_cell_size = max(1, int(cell_size))
        self._potential_height = int(height)
        self._prev_phi = None
        self._potential_target = None

    def _potential_value(
        self,
        obs: dict[str, Any],
        priv_state: dict[str, Any] | None,
    ) -> tuple[float | None, int | None]:
        if not self._potential_fields or not priv_state:
            return None, None
        xy = _extract_xy(priv_state)
        if xy is None:
            return None, None
        row = self._potential_height - 1 - int(xy[1] // self._potential_cell_size)
        col = int(xy[0] // self._potential_cell_size)
        keys = _extract_keys(obs)
        exit_field = self._potential_fields[0]
        chosen = exit_field
        best = float("inf")
        for field in self._potential_fields[1:]:
            if field.target < 0 or (field.target < keys.size and keys[field.target]):
                continue
            if 0 <= row < field.dist.shape[0] and 0 <= col < field.dist.shape[1]:
                d = float(field.dist[row, col])
                if d < best:
                    best = d
                    chosen = field
        if not (0 <= row < chosen.dist.shape[0] and 0 <= col < chosen.dist.shape[1]):
            return 0.0, chosen.target
        d = float(chosen.dist[row, col])
        if not np.isfinite(d):
            return 0.0, chosen.target
        return max(0.0, 1.0 - d / chosen.max_dist), chosen.target

    def _to_cell(self, xy: tuple[float, float]) -> tuple[int, int]:
        cell = self.config.exploration_cell_size
        return math.floor(xy[0] / cell), math.floor(xy[1] / cell)

    def _delta_counter(
        self,
        priv_state: dict[str, Any] | None,
        keys: tuple[str, ...],
        prev_attr: str,
    ) -> float:
        curr = _first_present(priv_state, keys)
        if curr is None:
            return 0.0
        prev = getattr(self, prev_attr)
        setattr(self, prev_attr, curr)
        return max(0.0, curr - prev)

    def _door_reward(self, priv_state: dict[str, Any] | None) -> float:
        # The real env exposes no door counters; use sectors whose ceiling rose
        # above its initial height (vanilla Doom door opening).
        if priv_state is None or self._init_sector_ceiling is None:
            return 0.0
        ceilings = priv_state.get("sector_ceiling")
        if ceilings is None:
            return 0.0
        curr = np.asarray(ceilings, dtype=np.float32)
        if curr.shape != self._init_sector_ceiling.shape:
            return 0.0
        raised = np.flatnonzero((curr - self._init_sector_ceiling) >= self.config.door_ceiling_delta)
        newly_opened = [int(idx) for idx in raised if int(idx) not in self._opened_ceiling_sectors]
        if not newly_opened:
            return 0.0
        self._opened_ceiling_sectors.update(newly_opened)

        locks = priv_state.get("door_lock")
        arr = None if locks is None else np.asarray(locks)
        # If the wrapper could not map sector ids (every entry -1), we cannot tell
        # a door from another ceiling-raising special. Generated maps only raise
        # ceilings for doors, so pay the generic reward and warn once.
        lock_known = arr is not None and arr.size > 0 and bool(np.any(arr >= 0))
        if not lock_known and not self._door_lock_warned:
            self._door_lock_warned = True
            warnings.warn(
                "door_lock unavailable; paying generic door reward",
                RuntimeWarning,
                stacklevel=2,
            )

        reward = 0.0
        for idx in newly_opened:
            if not lock_known:
                reward += self.config.door_reward
                continue
            if arr is None or idx >= arr.size:
                continue
            lock = int(arr[idx])
            if lock < 0:
                continue  # non-door ceiling raise (lift/remote special): pay nothing
            reward += self.config.locked_door_reward if lock > 0 else self.config.door_reward
        return reward

    def step(
        self,
        obs: dict[str, Any],
        env_reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any] | None = None,
        priv_state: dict[str, Any] | None = None,
        action: Any | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute shaped reward and a per-component breakdown for one step."""
        del truncated  # reserved for future episode-end shaping
        cfg = self.config
        info = info or {}
        self._step_count += 1

        health = _extract_health(obs, priv_state)
        dead = bool(priv_state.get("dead", False)) if priv_state else False
        if terminated and health <= 0.0:
            dead = True

        # 1. Keys (0/1 vitals flags stay 1 once picked up)
        curr_keys = _extract_keys(obs)
        new_keys = int(np.sum(curr_keys & ~self._prev_keys))
        self._prev_keys = curr_keys
        r_key = new_keys * cfg.key_reward

        # 2. Doors (sector ceiling rise, classified by door_lock)
        r_door = self._door_reward(priv_state)

        # 3. Exploration (unique map cells; spinning yields 0; capped per episode)
        r_explore = 0.0
        moved = True
        xy = _extract_xy(priv_state)
        if xy is not None:
            if self._prev_xy is not None:
                moved = (abs(xy[0] - self._prev_xy[0]) + abs(xy[1] - self._prev_xy[1])) > 1.0
            self._prev_xy = xy
            cell = self._to_cell(xy)
            if cell not in self._visited_cells:
                self._visited_cells.add(cell)
                cap = cfg.exploration_cap if cfg.exploration_cap > 0 else float("inf")
                room = max(0.0, cap - self._explore_episode)
                r_explore = min(cfg.exploration_reward, room)
                self._explore_episode += r_explore
        self._last_moved = moved

        # 3b. Potential shaping towards the next key (or the exit once all keys
        # are held). This is potential-based, so it does not change the optimal
        # policy; it only supplies a dense training gradient. The field is never
        # part of the observation and is absent at inference.
        r_exit_potential = 0.0
        phi, target = self._potential_value(obs, priv_state)
        if phi is not None:
            if self._prev_phi is not None and target is not None and target == self._potential_target:
                r_exit_potential = self.config.exit_potential_scale * (
                    self.config.exit_potential_gamma * phi - self._prev_phi
                )
            self._prev_phi = phi
            self._potential_target = target

        # 4. Combat & survival
        kill_delta = self._delta_counter(priv_state, ("kills",), "_prev_kills")
        r_kill = kill_delta * cfg.kill_reward

        item_delta = self._delta_counter(priv_state, ("items",), "_prev_items")
        pickup_count = max(0.0, item_delta - new_keys)
        r_pickup = pickup_count * cfg.pickup_reward

        if priv_state and "damage_taken" in priv_state:
            taken_delta = self._delta_counter(priv_state, ("damage_taken",), "_prev_damage_taken")
        else:
            taken_delta = max(0.0, self._prev_health - health)
        self._prev_health = health
        r_dmg_taken = taken_delta * cfg.damage_taken_scale
        r_survival = 0.0 if dead else cfg.survival_reward

        # Wasted ammo / USE edges: shape ATTACK, doors, and exit-wall presses.
        r_attack = 0.0
        r_use = 0.0
        r_wall_use = 0.0
        r_weapon = 0.0
        if action is not None:
            buttons = np.asarray(action).reshape(-1)
            hit_types = np.asarray(obs["rays"]["hit_type"])
            fired = buttons.size > 6 and bool(buttons[6])
            enemy_hit = bool((hit_types == 4).any())
            if fired and not enemy_hit:
                r_attack = cfg.wasted_shot_penalty
            used = buttons.size > 7 and bool(buttons[7])
            if used and bool((hit_types == 2).any()):
                r_use = cfg.use_reward
            if used and bool((hit_types == 1).any()):
                # Exit is a USE switch on a wall; pay a capped exploration bonus
                # so the policy learns to press USE at walls (training only).
                room = max(0.0, cfg.wall_use_cap - self._wall_use_episode)
                r_wall_use = min(cfg.wall_use_reward, room)
                self._wall_use_episode += r_wall_use

            # Close-range weapon preference: 0 fist, 1 pistol, 2 shotgun, 3 chaingun.
            # Vitals order: 2 selected_weapon, 3 selected_weapon_ammo, 4 ammo_bullets,
            # 5 ammo_shells. Shotgun spends shells; chaingun spends bullets.
            vitals = np.asarray(obs["vitals"])
            weapon = int(vitals[2])
            selected_ammo = float(vitals[3])
            bullets = float(vitals[4])
            shells = float(vitals[5])
            close_enemy = bool(
                ((hit_types == 4) & (np.asarray(obs["rays"]["distance"]) < 0.30)).any()
            )
            heavy = weapon in (2, 3)
            heavy_loaded = (weapon == 2 and shells > 0) or (weapon == 3 and bullets > 0)
            if fired and close_enemy:
                if heavy and selected_ammo > 0:
                    r_weapon += cfg.weapon_close_reward
                elif weapon == 0 and (shells > 0 or bullets > 0):
                    r_weapon += cfg.weapon_close_penalty
                elif weapon == 1 and shells > 0:
                    r_weapon += cfg.weapon_close_penalty
            if buttons.size > 8 and bool(buttons[8]) and weapon != self._prev_weapon:
                if heavy and heavy_loaded:
                    room = max(0.0, cfg.weapon_switch_cap - self._weapon_switch_episode)
                    bonus = min(cfg.weapon_switch_reward, room)
                    r_weapon += bonus
                    self._weapon_switch_episode += bonus
                elif weapon == 0 and (shells > 0 or bullets > 0):
                    r_weapon += cfg.weapon_close_penalty
            self._prev_weapon = weapon

        # 5. Terminal outcomes (exit & death), each paid at most once.
        r_exit = 0.0
        exit_reached = bool(info.get("exit_reached", False)) or (
            terminated and not dead and env_reward >= 1.0
        )
        if exit_reached and not self._exit_awarded:
            self._exit_awarded = True
            health_frac = max(0.0, min(1.0, health / 100.0))
            time_frac = (
                max(0.0, 1.0 - (self._step_count / self.max_steps))
                if self.max_steps and self.max_steps > 0
                else 0.0
            )
            r_exit = (
                cfg.exit_reward
                + cfg.exit_health_bonus * health_frac
                + cfg.exit_time_bonus * time_frac
            )

        r_death = 0.0
        if dead and not self._death_penalized:
            self._death_penalized = True
            r_death = cfg.death_penalty

        # 6. Step/time penalty
        r_time = cfg.step_penalty

        total = (
            r_exit
            + r_death
            + r_key
            + r_door
            + r_explore
            + r_kill
            + r_pickup
            + r_survival
            + r_attack
            + r_use
            + r_wall_use
            + r_weapon
            + r_dmg_taken
            + r_time
            + r_exit_potential
        )

        breakdown = {
            "exit": float(r_exit),
            "death": float(r_death),
            "key": float(r_key),
            "door": float(r_door),
            "explore": float(r_explore),
            "kill": float(r_kill),
            "pickup": float(r_pickup),
            "survival": float(r_survival),
            "attack": float(r_attack),
            "use": float(r_use),
            "wall_use": float(r_wall_use),
            "weapon": float(r_weapon),
            "damage_taken": float(r_dmg_taken),
            "time": float(r_time),
            "exit_potential": float(r_exit_potential),
            "moved": 1.0 if moved else 0.0,
            "total": float(total),
        }
        return float(total), breakdown


class ShapedDoomEnv:
    """Wraps a DOOM environment with ``RewardShaper`` using ``privileged_state()``."""

    def __init__(
        self,
        env: Any,
        reward_config: RewardConfig | None = None,
        *,
        max_steps: int | None = None,
    ) -> None:
        self._env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.shaper = RewardShaper(reward_config, max_steps=max_steps)

    def set_potential_from_wad(self, wad_path: str) -> None:
        """Attach the generated-map exit/key BFS field (training only)."""
        if self.shaper.config.exit_potential_scale <= 0.0:
            return
        built = build_potential_fields(wad_path)
        if built is not None:
            self.shaper.set_potential_fields(*built)

    def privileged_state(self) -> dict[str, Any]:
        return self._env.privileged_state()

    def reset(
        self,
        seed: int | None = None,
        *,
        keep_exploration: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        obs, info = self._env.reset(seed=seed) if seed is not None else self._env.reset()
        priv = self._safe_priv_state()
        self.shaper.reset(obs, priv, keep_exploration=keep_exploration)
        return obs, dict(info) if info is not None else {}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        obs, raw_reward, terminated, truncated, info = self._env.step(action)
        info = dict(info) if info is not None else {}
        priv = self._safe_priv_state()
        shaped, breakdown = self.shaper.step(
            obs,
            float(raw_reward),
            bool(terminated),
            bool(truncated),
            info=info,
            priv_state=priv,
            action=action,
        )
        info["raw_reward"] = float(raw_reward)
        info["reward_breakdown"] = breakdown
        info["moved"] = bool(breakdown.get("moved", 1.0) > 0.5)
        return obs, shaped, bool(terminated), bool(truncated), info

    def _safe_priv_state(self) -> dict[str, Any] | None:
        fn = getattr(self._env, "privileged_state", None)
        return fn() if callable(fn) else None

    def close(self) -> None:
        self._env.close()


class _SimpleBox:
    """Minimal space descriptor for dry-run tests without requiring gymnasium."""

    def __init__(self, shape: tuple[int, ...], dtype: Any) -> None:
        self.shape = shape
        self.dtype = np.dtype(dtype)


class _SimpleMultiBinary(_SimpleBox):
    def __init__(self, n: int) -> None:
        super().__init__((n,), np.int8)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        gen = rng or np.random.default_rng()
        return gen.integers(0, 2, size=self.shape, dtype=np.int8)


class SyntheticDoomEnv:
    """Contract-compatible synthetic env for ``--dry-run`` plumbing checks."""

    def __init__(self, episode_ticks: int = 2100, render_buffers: bool = False) -> None:
        self.max_steps = max(1, episode_ticks // 4)
        self.render_buffers = render_buffers
        self.observation_space = {
            "rgb": _SimpleBox((120, 160, 3), np.uint8),
            "depth": _SimpleBox((120, 160), np.uint8),
            "vitals": _SimpleBox((17,), np.float32),
            "rays": {
                "distance": _SimpleBox((64,), np.float32),
                "hit_type": _SimpleBox((64,), np.int64),
            },
            "visible_entities": {
                "features": _SimpleBox((32, 5), np.float32),
                "entity_type": _SimpleBox((32,), np.int64),
                "mask": _SimpleBox((32,), np.int8),
            },
        }
        self.action_space = _SimpleMultiBinary(9)
        self._rng = np.random.default_rng(0)
        self._step_idx = 0
        self._x = 0.0
        self._y = 0.0
        self._health = 100.0
        self._key_blue = 0.0
        self._kills = 0
        self._closed = False

    def _obs(self) -> dict[str, Any]:
        vitals = np.zeros(17, dtype=np.float32)
        vitals[0] = self._health
        vitals[8] = self._key_blue
        rgb_shape = (120, 160, 3)
        depth_shape = (120, 160)
        return {
            "rgb": (
                self._rng.integers(0, 255, size=rgb_shape, dtype=np.uint8)
                if self.render_buffers
                else np.zeros(rgb_shape, dtype=np.uint8)
            ),
            "depth": (
                self._rng.integers(0, 255, size=depth_shape, dtype=np.uint8)
                if self.render_buffers
                else np.zeros(depth_shape, dtype=np.uint8)
            ),
            "vitals": vitals,
            "rays": {
                "distance": np.ones(64, dtype=np.float32),
                "hit_type": np.zeros(64, dtype=np.int64),
            },
            "visible_entities": {
                "features": np.zeros((32, 5), dtype=np.float32),
                "entity_type": np.zeros(32, dtype=np.int64),
                "mask": np.zeros(32, dtype=np.int8),
            },
        }

    def privileged_state(self) -> dict[str, Any]:
        return {
            "x": self._x,
            "y": self._y,
            "health": self._health,
            "dead": self._health <= 0.0,
            "kills": self._kills,
            "damage_dealt": float(self._kills * 20),
            "damage_taken": max(0.0, 100.0 - self._health),
            "sector_floor": np.zeros(4, dtype=np.float32),
            "sector_ceiling": np.full(4, 128.0 if self._step_idx < 4 else 192.0, dtype=np.float32),
        }

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_idx = 0
        self._x = 96.0
        self._y = 96.0
        self._health = 100.0
        self._key_blue = 0.0
        self._kills = 0
        return self._obs(), {"exit_reached": False}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        arr = np.asarray(action)
        if arr.shape != (9,) or not np.isin(arr, (0, 1)).all():
            raise ValueError(f"Invalid action: expected binary shape (9,), got {arr.shape}")

        self._step_idx += 1
        if arr[0]:  # MOVE_FORWARD
            self._x += 24.0
        if arr[2]:  # MOVE_LEFT
            self._y += 24.0
        if self._step_idx == 3:
            self._key_blue = 1.0
        if arr[6] and self._step_idx == 5:  # ATTACK
            self._kills += 1

        exit_reached = self._step_idx >= min(16, self.max_steps)
        truncated = not exit_reached and self._step_idx >= self.max_steps
        raw_reward = 1.0 if exit_reached else 0.0
        return self._obs(), raw_reward, exit_reached, truncated, {"exit_reached": exit_reached}

    def close(self) -> None:
        self._closed = True


def make_shaped_doom_env(
    *,
    wad_path: str,
    map_name: str,
    episode_ticks: int,
    render_buffers: bool,
    dry_run: bool,
    reward_config: RewardConfig,
    wad_pool: tuple[str, ...] | list[str] | None = None,
    seed: int = 0,
) -> ShapedDoomEnv | MultiMapDoomEnv:
    """Picklable factory creating a shaped DOOM env for ``spawn`` workers."""
    max_steps = max(1, episode_ticks // 4)
    if wad_pool:
        return MultiMapDoomEnv(
            wad_pool=list(wad_pool),
            map_name=map_name,
            episode_ticks=episode_ticks,
            render_buffers=render_buffers,
            dry_run=dry_run,
            reward_config=reward_config,
            seed=seed,
        )
    if dry_run:
        base_env: Any = SyntheticDoomEnv(
            episode_ticks=episode_ticks,
            render_buffers=render_buffers,
        )
    else:
        from doom_env import make_env

        base_env = make_env(
            wad_path,
            map_name,
            episode_ticks=episode_ticks,
            render_buffers=render_buffers,
        )
    shaped = ShapedDoomEnv(base_env, reward_config=reward_config, max_steps=max_steps)
    if not dry_run:
        shaped.set_potential_from_wad(wad_path)
    return shaped


class MultiMapDoomEnv:
    """Shaped DOOM wrapper that samples across a dynamic pool of WADs on ``reset()``.

    Supports ``set_wad_pool(wad_paths)`` via ``SubprocessVecEnv.call`` so a
    curriculum manager can shift tier distributions without respawning workers.
    """

    def __init__(
        self,
        wad_pool: list[str],
        *,
        map_name: str = "MAP01",
        episode_ticks: int = 2100,
        render_buffers: bool = False,
        dry_run: bool = False,
        reward_config: RewardConfig | None = None,
        seed: int = 0,
        map_switch_every: int = 4,
    ) -> None:
        if not wad_pool:
            raise ValueError("wad_pool must be non-empty")
        self._wad_pool = list(wad_pool)
        self._map_name = map_name
        self._episode_ticks = episode_ticks
        self._render_buffers = render_buffers
        self._dry_run = dry_run
        self._reward_config = reward_config or RewardConfig()
        self._max_steps = max(1, episode_ticks // 4)
        self._rng = np.random.default_rng(seed)
        # Rebuilding a DoomGame + LevelGeometry on every episode is expensive; keep a
        # map for a few episodes and rely on the pool across workers for diversity.
        self._map_switch_every = max(1, int(map_switch_every))
        self._episodes_on_map = 0

        self._current_wad: str | None = None
        self._inner: ShapedDoomEnv | None = None
        self._ensure_env(self._wad_pool[0])

    @property
    def observation_space(self) -> Any:
        assert self._inner is not None
        return self._inner.observation_space

    @property
    def action_space(self) -> Any:
        assert self._inner is not None
        return self._inner.action_space

    @property
    def current_wad(self) -> str | None:
        return self._current_wad

    def set_wad_pool(self, wad_pool: list[str]) -> int:
        """Replace the worker's WAD pool for subsequent resets; returns pool size."""
        if not wad_pool:
            raise ValueError("wad_pool must be non-empty")
        self._wad_pool = list(wad_pool)
        self._episodes_on_map = self._map_switch_every  # force a switch on next reset
        return len(self._wad_pool)

    def _build_base(self, wad_path: str) -> Any:
        if self._dry_run:
            return SyntheticDoomEnv(
                episode_ticks=self._episode_ticks,
                render_buffers=self._render_buffers,
            )
        from doom_env import make_env

        return make_env(
            wad_path,
            self._map_name,
            episode_ticks=self._episode_ticks,
            render_buffers=self._render_buffers,
        )

    def _ensure_env(self, wad_path: str) -> None:
        if self._inner is not None and self._current_wad == wad_path:
            return
        if self._inner is not None:
            self._inner.close()
        base = self._build_base(wad_path)
        self._inner = ShapedDoomEnv(base, reward_config=self._reward_config, max_steps=self._max_steps)
        if not self._dry_run:
            self._inner.set_potential_from_wad(wad_path)
        self._current_wad = wad_path

    def privileged_state(self) -> dict[str, Any]:
        assert self._inner is not None
        return self._inner.privileged_state()

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        must_switch = (
            self._inner is None
            or self._episodes_on_map >= self._map_switch_every
            or self._current_wad not in self._wad_pool
        )
        if must_switch:
            chosen = self._wad_pool[int(self._rng.integers(0, len(self._wad_pool)))]
            self._ensure_env(chosen)
            self._episodes_on_map = 1
        else:
            chosen = self._current_wad
            self._episodes_on_map += 1
        assert self._inner is not None
        # Reset the explored set every episode; the per-episode cap stops the
        # 4-episode farming that persistence used to prevent.
        obs, info = self._inner.reset(seed=seed, keep_exploration=False)
        info["wad_path"] = chosen
        return obs, info

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        assert self._inner is not None
        return self._inner.step(action)

    def close(self) -> None:
        if self._inner is not None:
            self._inner.close()
            self._inner = None
