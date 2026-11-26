"""Reward-shaper correctness and scale-alignment tests."""

from __future__ import annotations

import numpy as np
import pytest

from training.doomrl.reward import RewardConfig, RewardShaper


def _obs(*, health: float = 100.0, keys: tuple[int, ...] = ()) -> dict:
    vitals = np.zeros(17, dtype=np.float32)
    vitals[0] = health
    for idx in keys:
        vitals[8 + idx] = 1.0
    return {
        "rgb": np.zeros((120, 160, 3), dtype=np.uint8),
        "depth": np.zeros((120, 160), dtype=np.uint8),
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


def _priv(
    *,
    x: float = 0.0,
    y: float = 0.0,
    health: float = 100.0,
    kills: int = 0,
    damage_taken: float = 0.0,
    ceilings: list[float] | None = None,
    locks: list[int] | None = None,
    dead: bool = False,
) -> dict:
    return {
        "x": x,
        "y": y,
        "health": health,
        "dead": dead,
        "kills": kills,
        "damage_taken": damage_taken,
        "sector_ceiling": None if ceilings is None else np.asarray(ceilings, np.float32),
        "door_lock": None if locks is None else np.asarray(locks, np.int64),
    }


def test_door_reward_classifies_locked_unlocked_and_non_door():
    cfg = RewardConfig(
        door_reward=0.5,
        locked_door_reward=3.0,
        exploration_reward=0.0,
        step_penalty=0.0,
    )
    shaper = RewardShaper(cfg)
    obs = _obs()
    shaper.reset(obs, _priv(ceilings=[128.0] * 4, locks=[0, 2, -1, 0]))

    _, breakdown = shaper.step(
        obs,
        0.0,
        False,
        False,
        {},
        _priv(ceilings=[192.0, 192.0, 192.0, 128.0], locks=[0, 2, -1, 0]),
    )
    # sector 0 unlocked door, sector 1 locked door, sector 2 non-door (no reward)
    assert breakdown["door"] == pytest.approx(0.5 + 3.0)


def test_non_door_ceiling_rise_pays_nothing():
    cfg = RewardConfig(door_reward=0.5, locked_door_reward=3.0, step_penalty=0.0)
    shaper = RewardShaper(cfg)
    obs = _obs()
    # door_lock is known (a real door exists), so a raised -1 sector is a non-door
    shaper.reset(obs, _priv(ceilings=[128.0, 128.0], locks=[0, -1]))
    _, breakdown = shaper.step(
        obs,
        0.0,
        False,
        False,
        {},
        _priv(ceilings=[128.0, 192.0], locks=[0, -1]),
    )
    assert breakdown["door"] == pytest.approx(0.0)


def test_unknown_door_lock_falls_back_to_generic():
    cfg = RewardConfig(door_reward=0.5, locked_door_reward=3.0, step_penalty=0.0)
    shaper = RewardShaper(cfg)
    obs = _obs()
    # all -1 means the wrapper could not map sector ids: pay generic, not locked
    shaper.reset(obs, _priv(ceilings=[128.0, 128.0], locks=[-1, -1]))
    _, breakdown = shaper.step(
        obs,
        0.0,
        False,
        False,
        {},
        _priv(ceilings=[192.0, 128.0], locks=[-1, -1]),
    )
    assert breakdown["door"] == pytest.approx(0.5)


def test_exit_health_bonus_is_clamped_to_one_health_bar():
    cfg = RewardConfig(exit_reward=20.0, exit_health_bonus=2.0, exit_time_bonus=4.0, step_penalty=0.0)
    shaper = RewardShaper(cfg, max_steps=10)
    obs = _obs(health=200.0)
    shaper.reset(obs, _priv(health=200.0))
    _, breakdown = shaper.step(
        obs,
        1.0,
        True,
        False,
        {"exit_reached": True},
        _priv(health=200.0),
    )
    assert breakdown["exit"] == pytest.approx(20.0 + 2.0 + 4.0 * 0.9)


def test_exit_awarded_once():
    cfg = RewardConfig(exit_reward=20.0, exit_health_bonus=0.0, exit_time_bonus=0.0, step_penalty=0.0)
    shaper = RewardShaper(cfg, max_steps=10)
    obs = _obs()
    shaper.reset(obs, _priv())
    _, first = shaper.step(obs, 1.0, True, False, {"exit_reached": True}, _priv())
    _, second = shaper.step(obs, 1.0, True, False, {"exit_reached": True}, _priv())
    assert first["exit"] == pytest.approx(20.0)
    assert second["exit"] == pytest.approx(0.0)


def test_exploration_is_per_map_cell_and_persists_across_episodes():
    cfg = RewardConfig(exploration_reward=0.04, exploration_cell_size=96.0, step_penalty=0.0)
    shaper = RewardShaper(cfg)
    obs = _obs()
    shaper.reset(obs, _priv(x=10.0))
    _, first = shaper.step(obs, 0.0, False, False, {}, _priv(x=110.0))
    assert first["explore"] == pytest.approx(0.04)

    shaper.reset(obs, _priv(x=110.0), keep_exploration=True)
    _, same_cell = shaper.step(obs, 0.0, False, False, {}, _priv(x=110.0))
    assert same_cell["explore"] == pytest.approx(0.0)

    _, new_cell = shaper.step(obs, 0.0, False, False, {}, _priv(x=210.0))
    assert new_cell["explore"] == pytest.approx(0.04)

    shaper.reset(obs, _priv(x=210.0), keep_exploration=False)
    _, spawn_cell = shaper.step(obs, 0.0, False, False, {}, _priv(x=210.0))
    assert spawn_cell["explore"] == pytest.approx(0.0)
    _, reearned = shaper.step(obs, 0.0, False, False, {}, _priv(x=306.0))
    assert reearned["explore"] == pytest.approx(0.04)


def test_moved_flag_is_zero_when_spinning():
    cfg = RewardConfig(step_penalty=0.0, exploration_reward=0.0)
    shaper = RewardShaper(cfg)
    obs = _obs()
    shaper.reset(obs, _priv(x=10.0, y=10.0))
    _, spin = shaper.step(obs, 0.0, False, False, {}, _priv(x=10.0, y=10.0))
    assert spin["moved"] == pytest.approx(0.0)
    _, move = shaper.step(obs, 0.0, False, False, {}, _priv(x=20.0, y=10.0))
    assert move["moved"] == pytest.approx(1.0)


def test_exit_dominates_a_full_exploration_sweep():
    cfg = RewardConfig()
    shaper = RewardShaper(cfg, max_steps=525)
    obs = _obs()
    shaper.reset(obs, _priv(x=0.0))
    exits = explore = total = 0.0
    for step in range(100):
        _, breakdown = shaper.step(
            obs,
            0.0,
            False,
            False,
            {},
            _priv(x=float(step * 96)),
        )
        exits += breakdown["exit"]
        explore += breakdown["explore"]
        total += breakdown["total"]
    _, final = shaper.step(
        obs,
        1.0,
        True,
        False,
        {"exit_reached": True},
        _priv(x=float(100 * 96)),
    )
    exits += final["exit"]
    explore += final["explore"]
    total += final["total"]
    assert exits / abs(total) >= 0.50
    assert explore / abs(total) <= 0.15


def test_beeline_exit_share():
    cfg = RewardConfig()
    shaper = RewardShaper(cfg, max_steps=525)
    obs = _obs()
    shaper.reset(obs, _priv(x=0.0))
    exits = total = 0.0
    for step in range(20):
        _, breakdown = shaper.step(obs, 0.0, False, False, {}, _priv(x=float(step * 96)))
        exits += breakdown["exit"]
        total += breakdown["total"]
    _, final = shaper.step(
        obs, 1.0, True, False, {"exit_reached": True}, _priv(x=float(20 * 96))
    )
    exits += final["exit"]
    total += final["total"]
    assert exits / abs(total) >= 0.70


def test_progression_map_reports_locked_doors(tmp_path):
    """Guard the silent `door_lock == -1` fallback on a real generated map."""
    pytest.importorskip("doom_env")
    from doom_env import make_env
    from training.mapgen import generate_layout, write_wad

    layout = generate_layout("progression", seed=123)
    wad = write_wad(layout, tmp_path / "progression.wad")
    env = make_env(str(wad), "MAP01", episode_ticks=200, render_buffers=False)
    try:
        env.reset(seed=0)
        locks = env.privileged_state()["door_lock"]
        assert locks is not None
        assert int(np.asarray(locks).max()) > 0
    finally:
        env.close()
