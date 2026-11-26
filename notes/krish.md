# Krish — work log

Branch: `krish` · Role: perception & architecture
Owns: `training/doomrl/obs.py`, `models.py`, `submission/model.py`,
`training/tests/test_models.py`.

Rules: append to the phase you are working in, commit this file at least once per
session, and complete the phase report before opening the phase PR to `dev`.

---

## Phase 1 — Encoders & forward pass

**Log**
- Implemented `training/doomrl/obs.py`: `encode_obs` and `encode_batch` tensorisers with fixed `VITALS_SCALE` and `ENTITY_SCALE` normalization constants (`OBS_NORM_STATS`) matching `docs/CONTRACT.md`. Produces `(B, 7, 64)` rays (distance + 6-way one-hot hit type), `(B, 17)` vitals, masked `(B, 32, 5)` entity features + type + mask, and optional `(B, 1, 120, 160)` depth.
- Implemented `training/doomrl/models.py`: 22 non-contradictory `MACRO_ACTIONS` (`macro_to_buttons`), `RayEncoder` (circular `Conv1d` -> 128), `VitalsEncoder` (MLP -> 64), `EntityEncoder` (embedding + MLP + masked mean/max pool -> 96), optional `DepthEncoder` (CNN -> 64), `Linear(256) -> GRU(256)`, and `DoomActorCritic` with single-step `(B, ...)` and sequence `(T, B, ...)` `done`-masked unrolls plus `act()`.
- Added `training/tests/test_models.py`: contract alignment checks, macro-action non-contradiction checks, encoding shapes/masking, single-step & sequence `done`-reset parity, backward gradient checks, and live `DoomEnv` integration test.

**Phase report** (at phase end)
- Done: `training/doomrl/obs.py`, `training/doomrl/models.py`, and `training/tests/test_models.py` implemented for Phase 1.
- Verified by (commands + result):
  - `uv run --no-sync pytest training/tests -v` -> 7 passed, 1 skipped (`test_mapgen.py` stub) in 2.98s.
  - `PYTHONIOENCODING=utf-8 uv run --no-sync python validate.py` -> PASSED (2 Windows platform warnings: CPU affinity & `/proc` RAM).
- Blocked / risks:
  - `env/` was missing on `origin/krish` (`.gitignore` line 153 `ENV/` ignored `env/` on case-insensitive Windows when scaffolded); copied `env/` locally (ignored by git) for `uv sync`. Needs a fix on `dev` (Yash/Arun).
  - `torch` is not yet in `pyproject.toml` (`train` group); installed into `.venv` locally via `uv pip install torch` without modifying `pyproject.toml`.
- Carried into phase 2:
  - Upgrade `EntityEncoder` pooling to masked self-attention and add the `31x31` ray-splat ego occupancy grid + `ConvGRU(24ch)` spatial memory module + single-thread CPU latency benchmark.

---

## Phase 2 — Ego-grid memory & entity attention

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 3:

---

## Phase 3 — Curiosity & export parity

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 4:

---

## Phase 4 — Release

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Final numbers (params, latency, checkpoint size):
