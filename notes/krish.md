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
- Implemented `RaySplatGrid` (`31x31` x 6 channels: free_space, wall, door, locked_door, enemy, item) with precomputed radial grid indices for zero-loop vectorized splatting.
- Implemented `ConvGRUCell` and `SpatialMemoryEncoder` (`31x31` grid -> stride-2 stem `16x16` -> `24ch` ConvGRU -> `96`-d spatial embedding) and introduced `RecurrentState(gru, spatial)` in `DoomActorCritic` with `done`-masked resets across both recurrent states in single-step `(B, ...)` and sequence `(T, B, ...)` modes.
- Upgraded `EntityEncoder` to per-entity MLP + 4-head masked self-attention (`nn.MultiheadAttention`) using a learned `[CLS]` query token that is always unmasked so zero-visible-entity observations remain strictly NaN-free.
- Added Phase 2 unit tests in `training/tests/test_models.py` (ray-splat directional geometry, entity attention masking invariance & empty safety, `RecurrentState` `done`-reset sequence parity, and single-thread CPU latency budget test).

**Phase report**
- Done: `training/doomrl/models.py` (`RaySplatGrid`, `ConvGRUCell`, `SpatialMemoryEncoder`, masked attention `EntityEncoder`, `RecurrentState`), `training/tests/test_models.py`, and `notes/krish.md`.
- Verified by:
  - `uv run --no-sync pytest training/tests -v` -> 40 passed in 9.11s (all `test_mapgen`, `test_models`, `test_training_phase1`).
  - Single-thread CPU benchmark (`torch.set_num_threads(1)`, 200 steps):
    - `use_depth=False`: 789,743 params (3.16 MB), mean 1.40 ms, p50 1.37 ms, p95 1.54 ms (vs 40 ms budget).
    - `use_depth=True`: 861,583 params (3.45 MB), mean 1.78 ms, p50 1.74 ms, p95 1.97 ms (vs 40 ms budget).
  - `PYTHONIOENCODING=utf-8 uv run --no-sync python validate.py` -> PASSED (2 Windows platform warnings).
- Blocked / risks:
  - `RecurrentState` is a `NamedTuple(gru, spatial)`; Yash's Phase 2 `ppo.py` rollout buffer should store/detach both `.gru` and `.spatial` (or treat `hidden` as a tuple of tensors).
- Carried into phase 3:
  - Add auxiliary forward dynamics, inverse action, and RND curiosity heads (`models.py`), export fixed normalization stats + weights, and implement `submission/model.py` with strict export parity.

---

## Phase 3 — Curiosity & export parity

**Log**
- Extended `training/doomrl/obs.py`: added `RND_FEATURE_DIM = 465`, `flatten_rnd_features()`, and `export_norm_stats()` / `load_norm_stats()` JSON helpers sharing `OBS_NORM_STATS`.
- Extended `training/doomrl/models.py`:
  - Added `DoomActorCritic.encode_with_latent(obs, hidden, done)` returning `(logits, value, next_hidden, z_fused)` while keeping `forward()` unchanged for `ppo.py`.
  - Added `RunningMeanStd` (buffer-backed Welford running stats), `RNDModule` (frozen target + trainable predictor over normalized `(rays, vitals)`), `ForwardDynamicsHead` (predicts `z_{t+1}` from `(z_t, a_t)`), `InverseDynamicsHead` (predicts `a_t` from `(z_t, z_{t+1})`), and bundled `CuriosityModule` with `done`-masked dynamics losses and `intrinsic_reward`.
- Implemented `submission/model.py`: self-contained inference copy (`DoomPolicy`, `encode_obs`, `OBS_NORM_STATS`, `MACRO_ACTIONS`, `RecurrentState`, `load_policy`) importing only stdlib, `numpy`, and `torch`, matching `DoomActorCritic` `state_dict` keys and outputs bit-for-bit (`max diff <= 1e-6`).
- Added Phase 3 tests in `training/tests/test_models.py`: `encode_with_latent` parity, `RNDModule` target freeze & predictor training, `CuriosityModule` `done`-masking & gradients, `OBS_NORM_STATS` JSON roundtrip, AST self-containment check on `submission/model.py`, and exact checkpoint export/load parity (`use_depth` False/True).

**Phase report**
- Done: `training/doomrl/obs.py`, `training/doomrl/models.py`, `submission/model.py`, `training/tests/test_models.py`, `notes/krish.md`.
- Verified by:
  - `uv run --no-sync pytest training/tests/test_models.py training/tests/test_ppo.py training/tests/test_mapgen.py training/tests/test_training_phase1.py -v` -> 64 passed in 22.99s.
  - `PYTHONIOENCODING=utf-8 uv run --no-sync python validate.py` -> PASSED (with expected Windows warnings + untracked `submission/model.py` notice prior to commit).
- Blocked / risks:
  - Note for **Arun**: `training/tests/test_agent.py` currently fails on `dev` because `training/export.py` and `submission/agent.py` still pass a single `torch.Tensor` hidden state `(1, 1, 256)` to `DoomActorCritic.forward()` instead of `RecurrentState(gru, spatial)` (or loading `submission.model.load_policy` directly). Needs an update in Arun's owned files.
- Carried into phase 4:
  - Final model freeze, end-to-end verification with Yash's trained checkpoint and Arun's updated `submission/agent.py` / `export.py` + `validate.py --docker` parity.

---

## Phase 4 — Release

**Log**
- Rebased `krish` onto `origin/dev` (`223ff6d`), incorporating Arun's Phase 3 `training/export.py` / `submission/agent.py` `RecurrentState(gru, spatial)` adaptation and Yash's Phase 3 `intrinsic.py` / `curriculum.py`.
- Froze model contract (`MODEL_CONTRACT_VERSION = "1.0.0"` and `ARCHITECTURE_SPEC`) across both `training/doomrl/models.py` and `submission/model.py` (`use_depth=False`, `hidden_dim=256`, `spatial_channels=24`, `spatial_grid=16`, `ego_grid_size=31`, `num_actions=22`, `OBS_NORM_STATS`).
- Added Phase 4 freeze and 3-way export parity tests in `training/tests/test_models.py`:
  - `test_architecture_freeze_and_state_dict_parity`: verifies identical `ARCHITECTURE_SPEC` and matching `state_dict` keys, shapes, and dtypes between `DoomActorCritic` and `submission.model.DoomPolicy` (`use_depth` False/True).
  - `test_three_way_export_parity_eager_submission_and_torchscript`: verifies `0.0` / `<= 1e-6` output and recurrent-state parity across `DoomActorCritic` (eager), `submission.model.DoomPolicy` (self-contained), and `training/export.py` TorchScript `policy.pt` + `submission.agent.DoomAgent` over multi-step rollouts with empty & populated entity masks.

**Phase report**
- Done: Model architecture frozen (`v1.0.0`), `submission/model.py` parity locked, 3-way export parity tests added, full suite and validator verified.
- Verified by:
  - `uv run --no-sync pytest training/tests -q` -> **76 passed** in `28.76s` (`test_agent.py`, `test_mapgen.py`, `test_models.py`, `test_phase3.py`, `test_ppo.py`, `test_training_phase1.py` all green).
  - `PYTHONIOENCODING=utf-8 uv run --no-sync python validate.py` -> **PASSED** (repo size `3.6 MB` of `1.0 GB`, init `2.0s`, 525 steps in `1.0s` of `21.0s` budget, step latency p50 `1.7 ms`, p99 `3.7 ms`, max `14 ms`).
- Blocked / risks:
  - Docker Desktop daemon is not running on this Windows host, so `validate.py --docker` needs to be run by Arun during final `dev -> master` release once Yash swaps in final trained weights.
- Final numbers (params, latency, checkpoint size):
  - Contract version: `1.0.0` (max abs diff across eager / `submission.model` / TorchScript: `0.0`)
  - Parameters: `789,743` (`3.16 MB` fp32; `use_depth=True`: `861,583` / `3.45 MB`)
  - 1-thread CPU latency: mean `1.49 ms`, p95 `1.74 ms` (vs `40 ms` budget)
  - Exported TorchScript size (`submission/weights/policy.pt`): `3.26 MB` (repo total `3.6 MB` / `1.0 GB`)
