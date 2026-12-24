"""Phase 3 tests: intrinsic curiosity (RND + forward/inverse), curriculum + replay mixing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from training.doomrl.curriculum import (
    STAGES,
    CurriculumConfig,
    CurriculumManager,
    StageGate,
    scaled_stage_gates,
)
from training.doomrl.intrinsic import IntrinsicConfig, IntrinsicCuriosity, RunningMeanStd
from training.doomrl.models import DoomActorCritic
from training.doomrl.obs import encode_obs
from training.doomrl.ppo import PPOConfig, RecurrentPPO, RolloutBuffer, load_checkpoint, save_checkpoint
from training.doomrl.reward import MultiMapDoomEnv, SyntheticDoomEnv
from training.doomrl.vec import make_vec_env
from training.train import TrainConfig, run_ppo_training


def _make_enc_batch(batch: int = 4, *, seed: int = 0) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    raw = {
        "vitals": rng.normal(size=(batch, 17)).astype(np.float32),
        "rays": {
            "distance": rng.uniform(0.05, 1.0, size=(batch, 64)).astype(np.float32),
            "hit_type": rng.integers(0, 6, size=(batch, 64), dtype=np.int64),
        },
        "visible_entities": {
            "features": np.zeros((batch, 32, 5), dtype=np.float32),
            "entity_type": np.zeros((batch, 32), dtype=np.int64),
            "mask": np.zeros((batch, 32), dtype=np.int8),
        },
    }
    return encode_obs(raw, device="cpu")


def test_running_mean_std_updates_and_roundtrips():
    rms = RunningMeanStd()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    rms.update(x)
    assert rms.mean == pytest.approx(2.5, abs=1e-3)
    assert rms.std == pytest.approx(float(x.std(unbiased=False)), abs=1e-2)

    state = rms.state_dict()
    rms2 = RunningMeanStd()
    rms2.load_state_dict(state)
    assert rms2.mean == pytest.approx(rms.mean)
    assert rms2.var == pytest.approx(rms.var)


def test_intrinsic_curiosity_masks_done_and_updates_predictors():
    torch.manual_seed(0)
    curiosity = IntrinsicCuriosity(IntrinsicConfig(int_coef=0.5, clip_intrinsic=5.0))
    obs_t = _make_enc_batch(4, seed=1)
    obs_tp1 = _make_enc_batch(4, seed=2)
    actions = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    dones = torch.tensor([False, True, False, True])

    int_rew = curiosity.compute_intrinsic_reward(obs_t, obs_tp1, actions, dones)
    assert int_rew.shape == (4,)
    assert float(int_rew[1]) == 0.0
    assert float(int_rew[3]) == 0.0
    assert float(int_rew[0]) > 0.0 and float(int_rew[2]) > 0.0

    # Training predictor should reduce RND/dynamics loss on repeated transitions
    opt = torch.optim.Adam(curiosity.parameters(), lr=1e-3)
    first_loss = None
    last_loss = None
    for _ in range(15):
        loss, metrics = curiosity.compute_losses(obs_t, obs_tp1, actions, dones)
        if first_loss is None:
            first_loss = float(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss
    assert all(math.isfinite(v) for v in metrics.values())


def test_scaled_stage_gates_fit_a_short_run():
    gates = scaled_stage_gates(160_000, 20)
    cumulative = sum(g.max_steps or 0 for g in gates[:-1])
    # A 30-minute, 20-env run is ~160k steps; it must reach gauntlet with
    # time left, and warmup must get at least one full episode per worker.
    assert cumulative < 160_000
    assert gates[0].max_steps >= 600 * 20
    assert gates[3].max_steps == 32_000
    assert gates[-1].max_steps is None


def test_curriculum_promotion_and_replay_mixing():
    gates = tuple(
        StageGate(stage=s, min_steps=100, max_steps=1000, target_exit_rate=0.6)
        for s in STAGES
    )
    mgr = CurriculumManager(
        CurriculumConfig(gates=gates, replay_mix_prob=0.25, eval_window=10, min_episodes_to_promote=5)
    )
    assert mgr.current_stage == "warmup"
    assert mgr.tier_distribution() == {"warmup": 1.0}
    assert mgr.assign_env_tiers(8) == ["warmup"] * 8

    # Below min_steps -> no promotion even with 100% exits
    assert not mgr.record(steps_delta=50, episode_returns=[10.0] * 5, exits=5)
    assert mgr.current_stage == "warmup"

    # Past min_steps with >= 60% exit rate -> promotes to combat
    assert mgr.record(steps_delta=60, episode_returns=[10.0] * 5, exits=4)
    assert mgr.current_stage == "combat"
    assert mgr.promotions == 1

    dist = mgr.tier_distribution()
    assert dist["combat"] == pytest.approx(0.75)
    assert dist["warmup"] == pytest.approx(0.25)

    assigned = mgr.assign_env_tiers(8)
    assert assigned.count("combat") == 6
    assert assigned.count("warmup") == 2

    # Roundtrip state
    saved = mgr.state_dict()
    mgr2 = CurriculumManager(CurriculumConfig(gates=gates, replay_mix_prob=0.25))
    mgr2.load_state_dict(saved)
    assert mgr2.current_stage == "combat"
    assert mgr2.promotions == 1


def test_multimap_env_and_vec_call_each_pool_switch():
    def make_mm(pool: list[str]) -> MultiMapDoomEnv:
        return MultiMapDoomEnv(pool, episode_ticks=40, dry_run=True, seed=0)

    vec = make_vec_env(
        [
            lambda: make_mm(["synthetic://warmup/0.wad"]),
            lambda: make_mm(["synthetic://warmup/1.wad"]),
        ],
        subprocess=False,
    )
    try:
        _, infos0 = vec.reset(seed=0)
        assert infos0[0]["wad_path"] == "synthetic://warmup/0.wad"
        assert infos0[1]["wad_path"] == "synthetic://warmup/1.wad"

        vec.call_each(
            "set_wad_pool",
            [(["synthetic://combat/0.wad"],), (["synthetic://warmup/9.wad"],)],
        )
        _, infos1 = vec.reset(seed=1)
        assert infos1[0]["wad_path"] == "synthetic://combat/0.wad"
        assert infos1[1]["wad_path"] == "synthetic://warmup/9.wad"
    finally:
        vec.close()


def test_ppo_with_curiosity_and_checkpoint_resume(tmp_path: Path):
    torch.manual_seed(0)
    vec = make_vec_env(
        [lambda: SyntheticDoomEnv(episode_ticks=40) for _ in range(2)],
        subprocess=False,
    )
    try:
        model = DoomActorCritic(use_depth=False)
        curiosity = IntrinsicCuriosity(IntrinsicConfig(int_coef=0.2))
        cfg = PPOConfig(rollout_steps=8, num_minibatches=2, chunk_len=4, update_epochs=1, target_kl=None)
        trainer = RecurrentPPO(model, cfg, device="cpu", curiosity=curiosity)
        buf = RolloutBuffer(cfg.rollout_steps, vec.num_envs, model.hidden_dim, use_depth=False)

        obs, _ = vec.reset(seed=0)
        hidden = model.init_hidden(vec.num_envs, device="cpu")
        ep_start = torch.ones(vec.num_envs, dtype=torch.bool)
        obs, hidden, ep_start, rstats = trainer.collect_rollout(vec, obs, hidden, ep_start, buf)
        assert rstats["int_reward_mean"] >= 0.0

        losses = trainer.update(buf, obs, hidden, ep_start)
        for key in ("rnd_loss", "forward_loss", "inverse_loss", "inv_acc", "int_reward_mean"):
            assert key in losses and math.isfinite(losses[key])

        ckpt_path = tmp_path / "phase3.pt"
        save_checkpoint(
            ckpt_path,
            model=model,
            optimizer=trainer.optimizer,
            global_step=16,
            update=1,
            ppo_config=cfg,
            curiosity=curiosity,
            curiosity_optimizer=trainer.curiosity_optimizer,
        )
        model2 = DoomActorCritic(use_depth=False)
        curiosity2 = IntrinsicCuriosity(IntrinsicConfig(int_coef=0.2))
        trainer2 = RecurrentPPO(model2, cfg, device="cpu", curiosity=curiosity2)
        load_checkpoint(
            ckpt_path,
            model2,
            trainer2.optimizer,
            curiosity=curiosity2,
            curiosity_optimizer=trainer2.curiosity_optimizer,
        )
        assert curiosity2.rms.mean == pytest.approx(curiosity.rms.mean)
        assert curiosity2.rms.var == pytest.approx(curiosity.rms.var)
    finally:
        vec.close()


def test_end_to_end_curriculum_plus_curiosity_dry_run(tmp_path: Path):
    curr_cfg = CurriculumConfig(
        gates=tuple(
            StageGate(stage=s, min_steps=16, max_steps=32, target_exit_rate=0.5)
            for s in STAGES
        ),
        replay_mix_prob=0.25,
        eval_window=10,
        min_episodes_to_promote=2,
    )
    cfg = TrainConfig(
        mode="ppo",
        num_envs=4,
        total_steps=96,
        episode_ticks=40,
        seed=5,
        device="cpu",
        run_dir=tmp_path,
        run_name="phase3_e2e",
        dummy_vec=False,
        dry_run=True,
        save_interval=1,
        curriculum=True,
        replay_mix=0.25,
        curiosity=True,
    )
    ppo_cfg = PPOConfig(rollout_steps=8, num_minibatches=2, chunk_len=4, update_epochs=1)
    summary = run_ppo_training(
        cfg,
        ppo_config=ppo_cfg,
        intrinsic_config=IntrinsicConfig(int_coef=0.2),
        curriculum_config=curr_cfg,
    )
    assert summary["total_steps"] == 96
    assert summary["curriculum_promotions"] >= 1
    assert summary["curriculum_stage"] != "warmup"
    assert Path(summary["latest_checkpoint"]).is_file()
    lines = [json.loads(ln) for ln in Path(summary["metrics_path"]).read_text(encoding="utf-8").splitlines()]
    assert "rnd_loss" in lines[-1] and "curriculum_stage" in lines[-1]
