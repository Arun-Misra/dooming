"""Contract tests for the exported evaluation agent (Arun, phase 2).

These use a randomly initialised export: they verify the export -> load -> act
path, not policy quality. Latency and memory remain `validate.py`'s job.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")


def test_export_load_and_act(tmp_path, monkeypatch):
    from training.export import export_policy

    export_policy(tmp_path, seed=0)
    assert (tmp_path / "policy.pt").is_file()
    assert (tmp_path / "meta.json").is_file()
    monkeypatch.setenv("DOOM_AGENT_WEIGHTS_DIR", str(tmp_path))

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


def test_meta_matches_contract(tmp_path):
    from training.export import export_policy

    export_policy(tmp_path, seed=1)
    import json

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["num_actions"] == len(meta["macro_actions"]) == 22
    assert all(len(row) == 9 for row in meta["macro_actions"])
    assert len(meta["norm"]["vitals_scale"]) == 17
    assert meta["num_rays"] == 64
