# doomrl (phase 2–3)

Planned modules, in build order. **No code here yet** — this file only fixes the
seams so later work does not sprawl. Read `../README.md` for the phase plan.

| Module | Responsibility | Phase |
| --- | --- | --- |
| `obs.py` | `observation dict -> tensors`; fixed normalisation stats shared with export | 2 |
| `models.py` | ray conv encoder, ego occupancy grid + ConvGRU, entity attention, GRU, 22 macro-action head | 2 |
| `reward.py` | privileged-state reward shaping (keys, doors, kills, damage, coverage, time) | 3 |
| `intrinsic.py` | RND target/predictor + forward/inverse curiosity heads | 3 |
| `ppo.py` | recurrent PPO, GAE, aux losses, checkpoints | 3 |
| `vec.py` | subprocess env workers (Windows-safe, no fork) | 3 |
| `curriculum.py` | warmup -> combat -> exploration -> progression -> gauntlet, with replay mixing | 3 |
| `evaluate.py` | held-out map suite, per-tier metrics table | 3 |

Rules for this package:

- It may import `doom_env` and use `privileged_state()` freely — this is training only.
- Anything `submission/agent.py` needs at inference must be duplicated into
  `submission/` (weights, architecture, normalisation stats), never imported from here.
