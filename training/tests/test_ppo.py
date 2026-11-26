"""Phase 2 tests for recurrent PPO, GAE, checkpoints, and end-to-end training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from training.doomrl.models import DoomActorCritic
from training.doomrl.obs import OBS_NORM_STATS, encode_obs
from training.doomrl.ppo import (
    PPOConfig,
    RecurrentPPO,
    RolloutBuffer,
    compute_gae,
    load_checkpoint,
    save_checkpoint,
)
from training.doomrl.reward import SyntheticDoomEnv
from training.doomrl.vec import make_vec_env
from training.train import TrainConfig, generate_training_maps, run_ppo_training


def _make_synthetic_env(episode_ticks: int = 40) -> SyntheticDoomEnv:
    return SyntheticDoomEnv(episode_ticks=episode_ticks, render_buffers=False)


def test_compute_gae_terminal_and_truncation_boundaries():
    # T=3, B=2: env 0 terminates at t=1 (true terminal), env 1 truncates at t=1 (bootstrapped)
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=torch.float32)
    values = torch.tensor([[0.5, 0.5], [1.0, 1.0], [1.5, 1.5]], dtype=torch.float32)
    dones_after = torch.tensor([[False, False], [True, True], [False, False]])
    truncated_mask = torch.tensor([[False, False], [False, True], [False, False]])
    bootstrap_values = torch.tensor([[0.0, 0.0], [0.0, 4.0], [0.0, 0.0]], dtype=torch.float32)
    next_value = torch.tensor([2.0, 2.0], dtype=torch.float32)

    gamma = 0.9
    lam = 0.8
    adv, ret = compute_gae(
        rewards,
        values,
        dones_after,
        next_value,
        gamma=gamma,
        gae_lambda=lam,
        bootstrap_values=bootstrap_values,
        truncated_mask=truncated_mask,
    )

    # t=2 (both envs nonterminal, bootstrap next_value=2.0)
    expected_adv2 = 3.0 + gamma * 2.0 - 1.5
    assert adv[2, 0] == pytest.approx(expected_adv2)
    assert adv[2, 1] == pytest.approx(expected_adv2)

    # t=1: env 0 terminated -> next_nonterminal=0 -> delta = 2.0 - 1.0
    expected_adv1_env0 = 2.0 - 1.0
    # env 1 truncated -> delta uses bootstrap_values[1,1]=4.0, but recursion resets
    expected_adv1_env1 = 2.0 + gamma * 4.0 - 1.0
    assert adv[1, 0] == pytest.approx(expected_adv1_env0)
    assert adv[1, 1] == pytest.approx(expected_adv1_env1)

    # t=0: both nonterminal
    assert adv[0, 0] == pytest.approx(1.0 + gamma * 1.0 - 0.5 + gamma * lam * expected_adv1_env0)
    assert adv[0, 1] == pytest.approx(1.0 + gamma * 1.0 - 0.5 + gamma * lam * expected_adv1_env1)
    torch.testing.assert_close(ret, adv + values)


def test_recurrent_ppo_collect_and_update_changes_weights():
    torch.manual_seed(0)
    vec = make_vec_env([_make_synthetic_env, _make_synthetic_env], subprocess=False)
    try:
        model = DoomActorCritic(use_depth=False)
        before_params = [p.detach().clone() for p in model.parameters()]

        cfg = PPOConfig(rollout_steps=8, num_minibatches=2, chunk_len=4, update_epochs=2, target_kl=None)
        trainer = RecurrentPPO(model, cfg, device="cpu")
        buf = RolloutBuffer(cfg.rollout_steps, vec.num_envs, model.hidden_dim, use_depth=False)

        obs, _ = vec.reset(seed=0)
        hidden = model.init_hidden(vec.num_envs, device="cpu")
        ep_start = torch.ones(vec.num_envs, dtype=torch.bool)

        obs, hidden, ep_start, rstats = trainer.collect_rollout(vec, obs, hidden, ep_start, buf)
        assert buf.full
        assert buf.obs["rays"].shape == (8, 2, 7, 64)
        assert buf.actions.shape == (8, 2)
        assert len(rstats["completed_returns"]) >= 0

        losses = trainer.update(buf, obs, hidden, ep_start, progress=0.1)
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "grad_norm"):
            assert math.isfinite(losses[key]), f"{key} was not finite: {losses[key]}"

        changed = any(
            not torch.equal(p0, p1.detach())
            for p0, p1 in zip(before_params, model.parameters(), strict=True)
        )
        assert changed
    finally:
        vec.close()


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path):
    model = DoomActorCritic(use_depth=False)
    ppo_cfg = PPOConfig(rollout_steps=16, lr=1e-4)
    trainer = RecurrentPPO(model, ppo_cfg, device="cpu")

    ckpt_path = tmp_path / "checkpoints" / "latest.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=trainer.optimizer,
        global_step=1024,
        update=4,
        ppo_config=ppo_cfg,
        extra={"mean_return": 12.5},
    )
    assert ckpt_path.is_file()

    reloaded = DoomActorCritic(use_depth=False)
    reloaded_trainer = RecurrentPPO(reloaded, ppo_cfg, device="cpu")
    meta = load_checkpoint(ckpt_path, reloaded, reloaded_trainer.optimizer, device="cpu")
    assert meta["global_step"] == 1024
    assert meta["update"] == 4
    assert meta["obs_norm_stats"] == OBS_NORM_STATS
    assert meta["extra"]["mean_return"] == pytest.approx(12.5)

    env = _make_synthetic_env()
    raw_obs, _ = env.reset(seed=0)
    enc = encode_obs(raw_obs, device="cpu")
    with torch.no_grad():
        l1, v1, h1 = model(enc)
        l2, v2, h2 = reloaded(enc)
    torch.testing.assert_close(l1, l2)
    torch.testing.assert_close(v1, v2)
    torch.testing.assert_close(h1, h2)


def test_generate_training_maps_creates_tier_wads(tmp_path: Path):
    paths = generate_training_maps(("warmup", "combat"), num_maps=4, out_dir=tmp_path, seed=1)
    assert len(paths) == 4
    assert all(p.is_file() and p.suffix == ".wad" for p in paths)
    assert "warmup" in paths[0].name
    assert "combat" in paths[1].name


def test_run_ppo_training_and_resume_dry_run(tmp_path: Path):
    cfg = TrainConfig(
        mode="ppo",
        num_envs=2,
        total_steps=64,
        episode_ticks=40,
        seed=3,
        device="cpu",
        run_dir=tmp_path,
        run_name="ppo_smoke",
        dummy_vec=False,
        dry_run=True,
        save_interval=1,
    )
    ppo_cfg = PPOConfig(rollout_steps=16, num_minibatches=2, chunk_len=8, update_epochs=2)
    summary = run_ppo_training(cfg, ppo_config=ppo_cfg)

    assert summary["total_steps"] == 64
    assert summary["updates"] == 2
    assert summary["episodes_completed"] >= 2
    assert Path(summary["latest_checkpoint"]).is_file()
    metrics_lines = Path(summary["metrics_path"]).read_text(encoding="utf-8").splitlines()
    assert len(metrics_lines) == 2
    assert "policy_loss" in json.loads(metrics_lines[-1])

    # Resume from latest.pt up to 96 steps
    resumed_cfg = TrainConfig(
        mode="ppo",
        num_envs=2,
        total_steps=96,
        episode_ticks=40,
        seed=3,
        device="cpu",
        run_dir=tmp_path,
        run_name="ppo_smoke",
        dummy_vec=True,
        dry_run=True,
        save_interval=1,
        resume=Path(summary["latest_checkpoint"]),
    )
    resumed = run_ppo_training(resumed_cfg, ppo_config=ppo_cfg)
    assert resumed["total_steps"] == 96
    assert resumed["updates"] == 3
    resumed_lines = Path(resumed["metrics_path"]).read_text(encoding="utf-8").splitlines()
    assert len(resumed_lines) == 3


def test_ppo_live_tier1_tier2_smoke(tmp_path: Path):
    pytest.importorskip("vizdoom")
    pytest.importorskip("doom_env")

    cfg = TrainConfig(
        mode="ppo",
        tiers=("warmup", "combat"),
        num_maps=2,
        num_envs=2,
        total_steps=64,
        episode_ticks=400,
        seed=0,
        device="cpu",
        run_dir=tmp_path,
        run_name="live_ppo_smoke",
        dummy_vec=False,
        dry_run=False,
        save_interval=1,
    )
    ppo_cfg = PPOConfig(rollout_steps=16, num_minibatches=2, chunk_len=8, update_epochs=1)
    summary = run_ppo_training(cfg, ppo_config=ppo_cfg)
    assert summary["total_steps"] == 64
    assert Path(summary["latest_checkpoint"]).is_file()
