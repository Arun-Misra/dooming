"""Phase 1 spike: generated maps must load and contain key -> door -> exit.

Enable by removing the `skip` markers once `mapgen` is implemented.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="phase 1: mapgen not implemented yet")
def test_tier3_map_loads_and_exposes_semantics():
    from doom_env import make_env

    from training.mapgen.layout import generate_layout
    from training.mapgen.wad import write_wad

    layout = generate_layout("progression", seed=0)
    path = write_wad(layout, "training/maps/spike_t3.wad")

    env = make_env(path, "MAP01", episode_ticks=2100)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["rays"]["hit_type"].shape == (64,)
        assert (obs["vitals"][8:14] == 0).all()  # no keys at spawn
        assert len(env.privileged_state()["sector_floor"]) <= 2048
    finally:
        env.close()
