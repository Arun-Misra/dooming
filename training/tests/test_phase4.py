"""Phase 4 tests: hyperparameter presets, frozen-suite SHA-256 verification, sweeps, and export parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from training.doomrl.curriculum import STAGES, CurriculumConfig, StageGate
from training.doomrl.ppo import PPOConfig
from training.doomrl.reward import SyntheticDoomEnv
from training.export import export_policy
from training.mapgen.batch import generate_frozen_suite
from training.train import (
    HYPERPARAM_PRESETS,
    TrainConfig,
    discover_tier_pools,
    get_preset,
    run_hyperparam_sweep,
    run_ppo_training,
)


def test_hyperparam_presets_valid():
    for name in HYPERPARAM_PRESETS:
        p = get_preset(name)
        assert isinstance(p["ppo_config"], PPOConfig)
        assert 0.0 <= p["replay_mix"] <= 1.0
    with pytest.raises(ValueError):
        get_preset("nonexistent_preset")


def test_discover_tier_pools_verifies_frozen_manifest(tmp_path: Path):
    generate_frozen_suite(tmp_path, train_count=5, eval_seeds_per_tier=1)
    cfg = TrainConfig(
        map_dir=tmp_path / "train",
        curriculum=True,
        dry_run=False,
    )
    pools = discover_tier_pools(cfg, "frozen_ok")
    assert set(pools.keys()) == set(STAGES)
    assert all(len(v) == 1 for v in pools.values())

    # Tampering with a WAD must fail SHA-256 verification
    tampered_wad = Path(pools["warmup"][0])
    tampered_wad.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="Frozen manifest verification failed"):
        discover_tier_pools(cfg, "frozen_bad")


def test_run_hyperparam_sweep_ranks_and_writes_reports(tmp_path: Path):
    curr_cfg = CurriculumConfig(
        gates=tuple(
            StageGate(stage=s, min_steps=16, max_steps=32, target_exit_rate=0.5)
            for s in STAGES
        ),
        replay_mix_prob=0.25,
        eval_window=10,
        min_episodes_to_promote=2,
    )
    base = TrainConfig(
        num_envs=2,
        total_steps=32,
        episode_ticks=40,
        seed=0,
        device="cpu",
        run_dir=tmp_path,
        run_name="sweep_test",
        dummy_vec=True,
        dry_run=True,
        save_interval=1,
        curriculum=True,
        curiosity=True,
    )
    # Override fast_smoke & balanced rollout_steps? Wait: balanced uses rollout_steps=128 -> 1 update of 256 steps.
    # Let's test ("fast_smoke", "fast_smoke") or small steps; fast_smoke uses rollout_steps=32 (1 update of 64 steps).
    payload = run_hyperparam_sweep(base, ("fast_smoke", "high_explore"), curriculum_config=curr_cfg)
    assert payload["winner_preset"] in {"fast_smoke", "high_explore"}
    assert Path(payload["winner_checkpoint"]).is_file()
    assert (tmp_path / "sweep_test" / "sweep_summary.json").is_file()
    assert (tmp_path / "sweep_test" / "sweep_summary.md").is_file()
    assert (tmp_path / "sweep_test" / "00_fast_smoke" / "run_config.json").is_file()


def test_trained_checkpoint_exports_and_runs_submission_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from submission.agent import DoomAgent

    cfg = TrainConfig(
        num_envs=2,
        total_steps=32,
        episode_ticks=40,
        seed=1,
        device="cpu",
        run_dir=tmp_path,
        run_name="export_parity",
        dummy_vec=True,
        dry_run=True,
        save_interval=1,
    )
    summary = run_ppo_training(
        cfg,
        ppo_config=PPOConfig(rollout_steps=16, num_minibatches=2, chunk_len=8, update_epochs=1),
    )
    ckpt = Path(summary["best_checkpoint"] or summary["latest_checkpoint"])
    assert ckpt.is_file()

    weights_dir = tmp_path / "exported_weights"
    policy_path = export_policy(weights_dir, checkpoint=ckpt)
    assert policy_path.is_file()

    import torch

    payload = torch.load(policy_path, map_location="cpu", weights_only=False)
    assert payload["trained"] is True
    assert "model_state_dict" in payload and "obs_norm_stats" in payload

    monkeypatch.setenv("DOOM_AGENT_WEIGHTS", str(policy_path))
    env = SyntheticDoomEnv(episode_ticks=40)
    agent = DoomAgent(env.observation_space, env.action_space, "cpu")
    obs, _ = env.reset(seed=0)
    agent.reset()
    act = agent.act(obs)
    assert act.shape == (9,)
    assert np.isin(act, (0, 1)).all()
    env.close()
