"""Unit tests for observation encoding and Phase 2 DoomActorCritic (ConvGRU + entity attention)."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from training.doomrl.models import (
    EGO_GRID_CHANNELS,
    EGO_GRID_SIZE,
    MACRO_ACTIONS,
    NUM_MACRO_ACTIONS,
    SPATIAL_MEM_CHANNELS,
    SPATIAL_MEM_GRID,
    CuriosityModule,
    DoomActorCritic,
    EntityEncoder,
    RaySplatGrid,
    RecurrentState,
    RNDModule,
    macro_to_buttons,
)
from training.doomrl.obs import (
    DEPTH_SHAPE,
    ENTITY_FEATURE_DIM,
    MAX_ENTITIES,
    NUM_ENTITY_TYPES,
    NUM_RAY_HIT_TYPES,
    NUM_RAYS,
    OBS_NORM_STATS,
    RND_FEATURE_DIM,
    VITALS_DIM,
    encode_batch,
    encode_obs,
    export_norm_stats,
    flatten_rnd_features,
    load_norm_stats,
)


def _fake_obs(rng: np.random.Generator, *, all_masked: bool = False) -> dict:
    mask = np.zeros(MAX_ENTITIES, dtype=np.int8) if all_masked else rng.integers(0, 2, size=MAX_ENTITIES, dtype=np.int8)
    return {
        "rgb": rng.integers(0, 256, size=(*DEPTH_SHAPE, 3), dtype=np.uint8),
        "depth": rng.integers(0, 256, size=DEPTH_SHAPE, dtype=np.uint8),
        "vitals": rng.uniform(-10.0, 150.0, size=VITALS_DIM).astype(np.float32),
        "rays": {
            "distance": rng.uniform(0.0, 1.0, size=NUM_RAYS).astype(np.float32),
            "hit_type": rng.integers(0, NUM_RAY_HIT_TYPES, size=NUM_RAY_HIT_TYPES if False else NUM_RAYS, dtype=np.int64),
        },
        "visible_entities": {
            "features": rng.uniform(-5.0, 5.0, size=(MAX_ENTITIES, ENTITY_FEATURE_DIM)).astype(np.float32),
            "entity_type": rng.integers(0, NUM_ENTITY_TYPES, size=MAX_ENTITIES, dtype=np.int64),
            "mask": mask,
        },
    }


def test_obs_constants_match_contract():
    doom_spaces = pytest.importorskip("doom_env.spaces")
    assert NUM_RAYS == doom_spaces.NUM_RAYS
    assert NUM_RAY_HIT_TYPES == len(doom_spaces.RAY_HIT_TYPES)
    assert MAX_ENTITIES == doom_spaces.MAX_ENTITIES
    assert ENTITY_FEATURE_DIM == len(doom_spaces.ENTITY_FEATURES)
    assert NUM_ENTITY_TYPES == len(doom_spaces.ENTITY_TYPES)
    assert VITALS_DIM == len(doom_spaces.VITALS_FIELDS)
    assert DEPTH_SHAPE == (doom_spaces.SCREEN_HEIGHT, doom_spaces.SCREEN_WIDTH)
    assert MACRO_ACTIONS.shape[1] == len(doom_spaces.BUTTONS)


def test_macro_actions_valid_and_non_contradictory():
    assert NUM_MACRO_ACTIONS == 22
    assert MACRO_ACTIONS.shape == (22, 9)
    assert MACRO_ACTIONS.dtype == np.int8
    assert np.all((MACRO_ACTIONS == 0) | (MACRO_ACTIONS == 1))
    assert np.all((MACRO_ACTIONS[:, 0] & MACRO_ACTIONS[:, 1]) == 0)
    assert np.all((MACRO_ACTIONS[:, 2] & MACRO_ACTIONS[:, 3]) == 0)
    assert np.all((MACRO_ACTIONS[:, 4] & MACRO_ACTIONS[:, 5]) == 0)

    btns = macro_to_buttons(np.array([0, 1, 20, 21]))
    assert btns.shape == (4, 9)
    assert btns[0].sum() == 0
    assert btns[2, 7] == 1 and btns[2].sum() == 1
    assert btns[3, 8] == 1 and btns[3].sum() == 1


def test_encode_obs_and_batch_shapes():
    rng = np.random.default_rng(42)
    single = _fake_obs(rng)
    enc = encode_obs(single, include_depth=True)

    assert enc["rays"].shape == (1, 7, NUM_RAYS)
    assert enc["rays"].dtype == torch.float32
    assert torch.allclose(enc["rays"][:, 1:, :].sum(dim=1), torch.ones(1, NUM_RAYS))
    assert enc["vitals"].shape == (1, VITALS_DIM)
    assert enc["entity_features"].shape == (1, MAX_ENTITIES, ENTITY_FEATURE_DIM)
    assert enc["entity_type"].shape == (1, MAX_ENTITIES)
    assert enc["entity_mask"].shape == (1, MAX_ENTITIES)
    assert enc["depth"].shape == (1, 1, *DEPTH_SHAPE)
    assert (enc["depth"] >= 0.0).all() and (enc["depth"] <= 1.0).all()

    batch = encode_batch([_fake_obs(rng) for _ in range(4)], include_depth=False)
    assert "depth" not in batch
    assert batch["rays"].shape == (4, 7, NUM_RAYS)
    assert batch["vitals"].shape == (4, VITALS_DIM)

    masked_enc = encode_obs(_fake_obs(rng, all_masked=True))
    assert (masked_enc["entity_features"] == 0).all()
    assert (masked_enc["entity_type"] == 0).all()


def test_ray_splat_ego_grid_geometry():
    splat = RaySplatGrid()
    rays = torch.zeros(1, 7, NUM_RAYS, dtype=torch.float32)
    rays[:, 0, :] = 1.0
    rays[:, 1, :] = 1.0  # default hit_type = 0 (none)

    # Ray 0 (straight ahead): wall (hit_type=1 -> channel 1) at distance 0.5 -> row 7, col 15
    rays[0, 0, 0] = 0.5
    rays[0, 1, 0] = 0.0
    rays[0, 2, 0] = 1.0

    # Ray 16 (90 deg left): locked_door (hit_type=3 -> channel 3) at distance 0.5 -> row 15, col 7
    rays[0, 0, 16] = 0.5
    rays[0, 1, 16] = 0.0
    rays[0, 4, 16] = 1.0

    grid = splat(rays)
    assert grid.shape == (1, EGO_GRID_CHANNELS, EGO_GRID_SIZE, EGO_GRID_SIZE)
    assert grid[0, 1, 7, 15] == 1.0  # wall straight ahead
    assert grid[0, 0, 10, 15] == 1.0  # free space in front of wall
    assert grid[0, 0, 2, 15] == 0.0  # no free space behind the wall along ray 0
    assert grid[0, 3, 15, 7] == 1.0  # locked door to the left


def test_entity_attention_masking_invariance_and_empty_safety():
    encoder = EntityEncoder(96)
    encoder.eval()

    feat = torch.randn(2, MAX_ENTITIES, ENTITY_FEATURE_DIM)
    etype = torch.randint(0, NUM_ENTITY_TYPES, (2, MAX_ENTITIES))
    mask = torch.zeros(2, MAX_ENTITIES, dtype=torch.bool)
    mask[0, :3] = True
    # Batch item 1 has zero visible entities (all masked).

    out1 = encoder(feat, etype, mask)
    assert out1.shape == (2, 96)
    assert torch.isfinite(out1).all()

    # Corrupt masked slots; output must remain strictly identical.
    feat2 = feat.clone()
    etype2 = etype.clone()
    feat2[0, 3:] = 999.0
    etype2[0, 3:] = 5
    feat2[1, :] = -999.0
    out2 = encoder(feat2, etype2, mask)
    assert torch.allclose(out1, out2, atol=1e-6)


@pytest.mark.parametrize("use_depth", [False, True])
def test_actor_critic_single_step_and_backward(use_depth: bool):
    rng = np.random.default_rng(7)
    batch = encode_batch([_fake_obs(rng), _fake_obs(rng, all_masked=True)], include_depth=use_depth)
    model = DoomActorCritic(use_depth=use_depth)

    logits, value, hidden = model(batch)
    assert logits.shape == (2, NUM_MACRO_ACTIONS)
    assert value.shape == (2,)
    assert isinstance(hidden, RecurrentState)
    assert hidden.gru.shape == (1, 2, 256)
    assert hidden.spatial.shape == (2, SPATIAL_MEM_CHANNELS, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()

    loss = logits.pow(2).mean() + value.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


def test_actor_critic_sequence_and_done_reset():
    rng = np.random.default_rng(11)
    t_len, b_size = 5, 3
    steps = [encode_batch([_fake_obs(rng) for _ in range(b_size)]) for _ in range(t_len)]
    seq_obs = {k: torch.stack([s[k] for s in steps], dim=0) for k in steps[0]}
    done = torch.zeros(t_len, b_size, dtype=torch.bool)
    done[2, 1] = True

    model = DoomActorCritic(use_depth=False)
    model.eval()
    h0 = RecurrentState(
        gru=torch.randn(1, b_size, 256),
        spatial=torch.randn(b_size, SPATIAL_MEM_CHANNELS, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID),
    )

    logits_seq, value_seq, h_seq = model(seq_obs, hidden=h0, done=done)
    assert logits_seq.shape == (t_len, b_size, NUM_MACRO_ACTIONS)
    assert value_seq.shape == (t_len, b_size)

    h_step = h0
    for t in range(t_len):
        step_obs = {k: v[t] for k, v in seq_obs.items()}
        l_t, v_t, h_step = model(step_obs, hidden=h_step, done=done[t])
        assert torch.allclose(logits_seq[t], l_t, atol=1e-5)
        assert torch.allclose(value_seq[t], v_t, atol=1e-5)
    assert torch.allclose(h_seq.gru, h_step.gru, atol=1e-5)
    assert torch.allclose(h_seq.spatial, h_step.spatial, atol=1e-5)


def test_single_thread_cpu_latency_within_budget():
    rng = np.random.default_rng(123)
    raw = _fake_obs(rng)
    model = DoomActorCritic(use_depth=False)
    model.eval()
    hidden = model.init_hidden(1)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Warm-up
        for _ in range(10):
            enc = encode_obs(raw, include_depth=False)
            _, _, _, _, hidden = model.act(enc, hidden=hidden)

        times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            enc = encode_obs(raw, include_depth=False)
            _, _, _, _, hidden = model.act(enc, hidden=hidden)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev_threads)

    mean_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    # Official evaluation budget is 40 ms/decision on 1 CPU thread.
    assert mean_ms < 20.0, f"Single-thread CPU latency too high: mean={mean_ms:.2f}ms, p95={p95_ms:.2f}ms"


def test_actor_critic_act_with_doom_env():
    pytest.importorskip("vizdoom")
    from doom_env import make_env

    env = make_env("maps/two_rooms.wad", "MAP01", episode_ticks=200)
    try:
        obs, _ = env.reset(seed=0)
        model = DoomActorCritic(use_depth=True)
        model.eval()
        hidden = model.init_hidden(1)
        for _ in range(5):
            enc = encode_obs(obs, include_depth=True)
            idx, buttons, logp, val, hidden = model.act(enc, hidden=hidden)
            assert idx.shape == (1,)
            assert buttons.shape == (1, 9)
            assert env.action_space.contains(buttons[0])
            assert logp.shape == (1,) and val.shape == (1,)
            obs, _, terminated, truncated, _ = env.step(buttons[0])
            if terminated or truncated:
                break
    finally:
        env.close()


def test_encode_with_latent_matches_forward():
    rng = np.random.default_rng(19)
    t_len, b_size = 4, 2
    steps = [encode_batch([_fake_obs(rng) for _ in range(b_size)]) for _ in range(t_len)]
    seq_obs = {k: torch.stack([s[k] for s in steps], dim=0) for k in steps[0]}
    done = torch.zeros(t_len, b_size, dtype=torch.bool)
    done[2, 0] = True

    model = DoomActorCritic(use_depth=False)
    model.eval()
    h0 = model.init_hidden(b_size)

    logits_f, val_f, h_f = model(seq_obs, hidden=h0, done=done)
    logits_l, val_l, h_l, z_seq = model.encode_with_latent(seq_obs, hidden=h0, done=done)
    assert torch.allclose(logits_f, logits_l)
    assert torch.allclose(val_f, val_l)
    assert torch.allclose(h_f.gru, h_l.gru)
    assert torch.allclose(h_f.spatial, h_l.spatial)
    assert z_seq.shape == (t_len, b_size, 256)

    step_obs = {k: v[0] for k, v in seq_obs.items()}
    ls, vs, hs, zs = model.encode_with_latent(step_obs, hidden=h0)
    assert zs.shape == (b_size, 256)
    assert torch.allclose(ls, logits_f[0], atol=1e-6)
    assert torch.allclose(vs, val_f[0], atol=1e-6)


def test_rnd_module_target_frozen_and_predictor_trains():
    rng = np.random.default_rng(23)
    batch = encode_batch([_fake_obs(rng) for _ in range(8)])
    assert flatten_rnd_features(batch).shape == (8, RND_FEATURE_DIM)

    rnd = RNDModule()
    assert all(not p.requires_grad for p in rnd.target.parameters())
    assert all(p.requires_grad for p in rnd.predictor.parameters())

    opt = torch.optim.Adam(rnd.predictor.parameters(), lr=1e-2)
    initial_err = float(rnd(batch, update_stats=True).mean().item())
    assert rnd.obs_rms.count.item() > 1.0

    for _ in range(25):
        err = rnd(batch, update_stats=False).mean()
        opt.zero_grad()
        err.backward()
        opt.step()

    final_err = float(rnd(batch, update_stats=False).mean().item())
    assert final_err < initial_err


def test_curiosity_module_forward_inverse_and_done_masking():
    rng = np.random.default_rng(31)
    t_len, b_size = 4, 3
    steps = [encode_batch([_fake_obs(rng) for _ in range(b_size)]) for _ in range(t_len + 1)]
    obs_t = {k: torch.stack([s[k] for s in steps[:-1]], dim=0) for k in steps[0]}
    z_t = torch.randn(t_len, b_size, 256, requires_grad=True)
    z_next = torch.randn(t_len, b_size, 256, requires_grad=True)
    actions = torch.randint(0, NUM_MACRO_ACTIONS, (t_len, b_size))
    done = torch.zeros(t_len, b_size, dtype=torch.bool)
    done[1, 2] = True
    done[3, 0] = True

    curiosity = CuriosityModule()
    out = curiosity(obs_t, actions, z_t, z_next, done=done)
    assert out["rnd_error"].shape == (t_len, b_size)
    assert out["forward_error"].shape == (t_len, b_size)
    assert out["intrinsic_reward"].shape == (t_len, b_size)
    assert out["forward_error"][1, 2] == 0.0
    assert out["forward_error"][3, 0] == 0.0
    assert torch.isfinite(out["total_loss"])

    out["total_loss"].backward()
    assert z_t.grad is not None and torch.isfinite(z_t.grad).all()
    assert z_next.grad is not None and torch.isfinite(z_next.grad).all()


def test_obs_norm_stats_export_roundtrip(tmp_path):
    out_file = export_norm_stats(tmp_path / "norm_stats.json")
    loaded = load_norm_stats(out_file)
    assert loaded == OBS_NORM_STATS


@pytest.mark.parametrize("use_depth", [False, True])
def test_submission_model_self_contained_and_exact_export_parity(tmp_path, use_depth: bool):
    # 1. Verify submission/model.py never imports training/ or doom_env.
    model_path = Path(__file__).resolve().parents[2] / "submission" / "model.py"
    tree = ast.parse(model_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "training" not in imported
    assert "doom_env" not in imported
    assert "vizdoom" not in imported

    # 2. Save a training checkpoint and load it via submission.model.load_policy.
    from submission.model import DoomPolicy, encode_obs as sub_encode_obs, load_policy
    from training.doomrl.ppo import PPOConfig, save_checkpoint

    torch.manual_seed(99)
    train_model = DoomActorCritic(use_depth=use_depth).eval()
    opt = torch.optim.SGD(train_model.parameters(), lr=1e-3)
    ckpt_path = save_checkpoint(
        tmp_path / "ckpt.pt",
        model=train_model,
        optimizer=opt,
        global_step=100,
        update=2,
        ppo_config=PPOConfig(),
    )
    norm_path = export_norm_stats(tmp_path / "norm.json")

    sub_policy, norm_stats, macro = load_policy(ckpt_path, norm_stats_path=norm_path, device="cpu")
    assert isinstance(sub_policy, DoomPolicy)
    assert norm_stats == OBS_NORM_STATS
    assert np.array_equal(macro, MACRO_ACTIONS)

    rng = np.random.default_rng(77)
    h_train = train_model.init_hidden(1)
    h_sub = sub_policy.init_hidden(1)
    for _ in range(4):
        raw = _fake_obs(rng)
        enc_t = encode_obs(raw, include_depth=use_depth)
        enc_s = sub_encode_obs(raw, include_depth=use_depth, norm_stats=norm_stats)
        for k in enc_t:
            assert torch.allclose(enc_t[k], enc_s[k], atol=0.0)

        with torch.no_grad():
            lt, vt, h_train = train_model(enc_t, hidden=h_train)
            ls, vs, h_sub = sub_policy(enc_s, hidden=h_sub)
        assert torch.allclose(lt, ls, atol=1e-6)
        assert torch.allclose(vt, vs, atol=1e-6)
        assert torch.allclose(h_train.gru, h_sub.gru, atol=1e-6)
        assert torch.allclose(h_train.spatial, h_sub.spatial, atol=1e-6)

        btn, _ = sub_policy.act_obs(raw, hidden=None, norm_stats=norm_stats, deterministic=True)
        assert btn.shape == (9,) and np.isin(btn, (0, 1)).all()


@pytest.mark.parametrize("use_depth", [False, True])
def test_architecture_freeze_and_state_dict_parity(use_depth: bool):
    from submission.model import (
        ARCHITECTURE_SPEC as SUB_SPEC,
        MODEL_CONTRACT_VERSION as SUB_VER,
        DoomPolicy,
    )
    from training.doomrl.models import ARCHITECTURE_SPEC, MODEL_CONTRACT_VERSION

    assert MODEL_CONTRACT_VERSION == SUB_VER == "1.0.0"
    assert ARCHITECTURE_SPEC == SUB_SPEC

    train_sd = DoomActorCritic(use_depth=use_depth).state_dict()
    sub_sd = DoomPolicy(use_depth=use_depth).state_dict()
    assert list(train_sd.keys()) == list(sub_sd.keys())
    for key in train_sd:
        assert train_sd[key].shape == sub_sd[key].shape, f"shape mismatch for {key}"
        assert train_sd[key].dtype == sub_sd[key].dtype, f"dtype mismatch for {key}"


def test_three_way_export_parity_eager_submission_and_torchscript(tmp_path, monkeypatch):
    """Verify training DoomActorCritic, submission.model.DoomPolicy, and TorchScript DoomAgent match."""
    from submission.agent import DoomAgent
    from submission.model import encode_obs as sub_encode_obs, load_policy
    from training.doomrl.ppo import PPOConfig, save_checkpoint
    from training.export import export_policy

    torch.manual_seed(123)
    eager = DoomActorCritic(use_depth=False).eval()
    opt = torch.optim.SGD(eager.parameters(), lr=1e-3)
    ckpt_path = save_checkpoint(
        tmp_path / "best.pt",
        model=eager,
        optimizer=opt,
        global_step=256,
        update=4,
        ppo_config=PPOConfig(),
    )
    export_dir = tmp_path / "weights"
    export_policy(export_dir, checkpoint=ckpt_path)

    sub_policy, norm_stats, _ = load_policy(ckpt_path, norm_stats_path=export_dir / "meta.json")
    traced = torch.jit.load(str(export_dir / "policy.pt"), map_location="cpu").eval()
    monkeypatch.setenv("DOOM_AGENT_WEIGHTS_DIR", str(export_dir))
    agent = DoomAgent(None, None, "cpu")
    agent.reset()

    rng = np.random.default_rng(314)
    h_eager = eager.init_hidden(1)
    h_sub = sub_policy.init_hidden(1)
    gru_ts, sp_ts = eager.init_hidden(1)

    for step in range(8):
        raw = _fake_obs(rng, all_masked=(step % 2 == 1))
        enc_e = encode_obs(raw, include_depth=False)
        enc_s = sub_encode_obs(raw, include_depth=False, norm_stats=norm_stats)

        with torch.no_grad():
            le, ve, h_eager = eager(enc_e, h_eager)
            ls, vs, h_sub = sub_policy(enc_s, h_sub)
            lt, vt, gru_ts, sp_ts = traced(
                enc_e["rays"],
                enc_e["vitals"],
                enc_e["entity_features"],
                enc_e["entity_type"],
                enc_e["entity_mask"],
                gru_ts,
                sp_ts,
            )

        assert torch.allclose(le, ls, atol=1e-6)
        assert torch.allclose(ve, vs, atol=1e-6)
        assert torch.allclose(le, lt, atol=1e-6)
        assert torch.allclose(ve, vt, atol=1e-6)
        assert torch.allclose(h_eager.gru, h_sub.gru, atol=1e-6)
        assert torch.allclose(h_eager.spatial, h_sub.spatial, atol=1e-6)
        assert torch.allclose(h_eager.gru, gru_ts, atol=1e-6)
        assert torch.allclose(h_eager.spatial, sp_ts, atol=1e-6)

        agent_btn = agent.act(raw)
        eager_btn = macro_to_buttons(int(le.argmax(dim=-1).item()))
        if eager_btn[7] == 0:
            np.testing.assert_array_equal(agent_btn, eager_btn)
