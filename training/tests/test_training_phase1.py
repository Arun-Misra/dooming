"""Unit tests for Yash's Phase 1 training plumbing: reward, vec envs, train CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from training.doomrl.reward import RewardConfig, RewardShaper, SyntheticDoomEnv
from training.doomrl.vec import RemoteWorkerError, SubprocessVecEnv, make_vec_env
from training.train import REPO_ROOT, TrainConfig, resolve_device, run_phase1_rollout


def _make_obs(*, health: float = 100.0, keys: tuple[int, ...] = ()) -> dict:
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


def _make_synthetic_env(episode_ticks: int = 40) -> SyntheticDoomEnv:
    return SyntheticDoomEnv(episode_ticks=episode_ticks, render_buffers=False)


def _failing_env() -> SyntheticDoomEnv:
    raise ValueError("boom during env init")


def test_reward_shaper_keys_doors_exploration_combat_and_exit():
    cfg = RewardConfig(
        exit_reward=10.0,
        exit_health_bonus=2.0,
        exit_time_bonus=2.0,
        death_penalty=-5.0,
        key_reward=3.0,
        door_reward=0.75,
        kill_reward=1.5,
        damage_dealt_scale=0.01,
        damage_taken_scale=-0.02,
        exploration_reward=0.2,
        exploration_cell_size=64.0,
        step_penalty=-0.01,
    )
    shaper = RewardShaper(cfg, max_steps=10)
    obs0 = _make_obs(health=100.0)
    priv0 = {
        "x": 10.0,
        "y": 10.0,
        "health": 100.0,
        "dead": False,
        "kills": 0,
        "damage_dealt": 0.0,
        "damage_taken": 0.0,
        "sector_ceiling": np.array([128.0, 128.0], dtype=np.float32),
    }
    shaper.reset(obs0, priv0)

    # Spinning in the same cell gives no exploration bonus, only step penalty.
    r1, b1 = shaper.step(obs0, 0.0, False, False, {"exit_reached": False}, priv0)
    assert b1["explore"] == 0.0
    assert r1 == pytest.approx(-0.01)

    # Moving to a new cell, picking up blue key, opening a door, killing 1 enemy, taking 10 dmg.
    obs2 = _make_obs(health=90.0, keys=(0,))
    priv2 = {
        "x": 100.0,
        "y": 10.0,
        "health": 90.0,
        "dead": False,
        "kills": 1,
        "damage_dealt": 25.0,
        "damage_taken": 10.0,
        "sector_ceiling": np.array([128.0, 192.0], dtype=np.float32),
    }
    r2, b2 = shaper.step(obs2, 0.1, False, False, {"exit_reached": False}, priv2)
    assert b2["explore"] == pytest.approx(0.2)
    assert b2["key"] == pytest.approx(3.0)
    assert b2["door"] == pytest.approx(0.75)
    assert b2["kill"] == pytest.approx(1.5)
    assert b2["damage_dealt"] == pytest.approx(0.25)
    assert b2["damage_taken"] == pytest.approx(-0.20)
    assert r2 == pytest.approx(0.2 + 3.0 + 0.75 + 1.5 + 0.25 - 0.20 - 0.01)

    # Reaching the exit at step 3/10 with 90 health awards exit + health + time bonuses.
    r3, b3 = shaper.step(obs2, 1.0, True, False, {"exit_reached": True}, priv2)
    assert b3["exit"] == pytest.approx(10.0 + 2.0 * 0.9 + 2.0 * 0.7)
    assert b3["death"] == 0.0
    assert r3 == pytest.approx(b3["exit"] - 0.01)


def test_reward_shaper_death_penalized_once():
    shaper = RewardShaper(RewardConfig(death_penalty=-5.0, damage_taken_scale=0.0, step_penalty=0.0))
    obs0 = _make_obs(health=100.0)
    shaper.reset(obs0, {"x": 0.0, "y": 0.0, "health": 100.0, "dead": False})

    obs_dead = _make_obs(health=0.0)
    r, b = shaper.step(obs_dead, -1.0, True, False, {"exit_reached": False}, {"dead": True, "health": 0.0})
    assert b["death"] == pytest.approx(-5.0)
    assert r == pytest.approx(-5.0)

    r_again, b_again = shaper.step(obs_dead, 0.0, True, False, {"exit_reached": False}, {"dead": True, "health": 0.0})
    assert b_again["death"] == 0.0
    assert r_again == 0.0


@pytest.mark.parametrize("use_subprocess", [False, True])
def test_vec_env_autoreset_and_batching(use_subprocess: bool):
    vec = make_vec_env([_make_synthetic_env, _make_synthetic_env], subprocess=use_subprocess)
    try:
        assert vec.num_envs == 2
        obs, infos = vec.reset(seed=10)
        assert len(infos) == 2
        assert obs["vitals"].shape == (2, 17)
        assert obs["rays"]["distance"].shape == (2, 64)
        assert obs["visible_entities"]["mask"].shape == (2, 32)

        saw_done = False
        action = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1, 0, 0]], dtype=np.int8)
        for _ in range(15):
            obs, rewards, terms, truncs, infos = vec.step(action)
            assert rewards.shape == (2,)
            assert terms.shape == (2,)
            assert truncs.shape == (2,)
            if terms.any() or truncs.any():
                saw_done = True
                assert "final_observation" in infos[0]
                assert "final_info" in infos[0]
                break
        assert saw_done
    finally:
        vec.close()


def test_subprocess_vec_rejects_fork_and_surfaces_worker_errors():
    with pytest.raises(ValueError, match="fork"):
        SubprocessVecEnv([_make_synthetic_env], start_method="fork")

    with pytest.raises(RemoteWorkerError, match="boom during env init"):
        SubprocessVecEnv([_failing_env], start_method="spawn")


def test_resolve_device_cpu_and_auto():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_train_cli_dry_run_end_to_end(tmp_path: Path):
    cfg = TrainConfig(
        num_envs=2,
        total_steps=32,
        episode_ticks=40,
        seed=7,
        device="cpu",
        run_dir=tmp_path,
        run_name="smoke",
        dummy_vec=False,
        dry_run=True,
        log_interval=16,
    )
    summary = run_phase1_rollout(cfg)
    assert summary["total_steps"] >= 32
    assert summary["episodes_completed"] >= 2
    metrics_file = Path(summary["metrics_path"])
    assert metrics_file.is_file()
    lines = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert lines[-1]["device"] == "cpu"


def test_train_cli_subprocess_entrypoint_dry_run(tmp_path: Path):
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "train.py"),
            "--dry-run",
            "--num-envs",
            "2",
            "--total-steps",
            "32",
            "--episode-ticks",
            "40",
            "--run-dir",
            str(tmp_path),
            "--run-name",
            "cli_subproc",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["total_steps"] >= 32
    assert Path(payload["metrics_path"]).is_file()
