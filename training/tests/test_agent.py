"""Contract tests for the exported evaluation agent (Arun, phases 2-4).

These use a randomly initialised export: they verify export -> load -> act and the
submission model wiring, not policy quality. Latency and memory remain
`validate.py`'s job.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("torch")


def test_export_load_and_act(tmp_path, monkeypatch):
    from training.export import export_policy

    weights = export_policy(tmp_path, seed=0)
    assert weights.is_file()
    monkeypatch.setenv("DOOM_AGENT_WEIGHTS", str(weights))

    pytest.importorskip("vizdoom")
    from doom_env import make_env

    from submission.agent import DoomAgent

    env = make_env("maps/two_rooms.wad", "MAP01", episode_ticks=2100)
    try:
        obs, _ = env.reset(seed=0)
        agent = DoomAgent(env.observation_space, env.action_space, "cpu")

        action = agent.act(obs)
        assert action.shape == (9,)
        assert action.dtype == np.int8
        assert np.isin(action, (0, 1)).all()

        # reset() clears recurrent state: same observation -> same greedy action
        agent.reset()
        np.testing.assert_array_equal(action, agent.act(obs))

        # USE is never re-pressed inside the cooldown window
        agent.reset()
        previous = None
        for _ in range(40):
            current = agent.act(obs)
            if previous is not None and previous[7] == 1:
                assert current[7] == 0
            previous = current
    finally:
        env.close()


def test_checkpoint_payload_matches_submission_model(tmp_path):
    from training.export import export_policy

    weights = export_policy(tmp_path, seed=1)
    blob = torch.load(weights, map_location="cpu", weights_only=False)

    assert {"model_state_dict", "model_config", "obs_norm_stats"} <= set(blob)
    assert blob["trained"] is False
    assert blob["model_config"]["num_actions"] == 23
    assert len(blob["obs_norm_stats"]["vitals_scale"]) == 17
    assert blob["obs_norm_stats"]["clip_range"] == 10.0

    # The submission loader accepts the payload and reports the same macro table.
    from submission.model import DoomPolicy, load_policy

    policy, norm_stats, macro = load_policy(weights)
    assert isinstance(policy, DoomPolicy)
    assert macro.shape == (23, 9)
    assert len(norm_stats["vitals_scale"]) == 17
