# Yash — work log

Branch: `yash` · Role: training optimiser (PPO, rewards, curriculum, vec envs)
Owns: `training/doomrl/ppo.py`, `reward.py`, `intrinsic.py`, `curriculum.py`,
`vec.py`, `training/train.py`, `training/README.md`.

Rules: append to the phase you are working in, commit this file at least once per
session, and complete the phase report before opening the phase PR to `dev`.

---

## Phase 1 — Maps & plumbing

**Log**
- 2026-11-26: Switched to `yash` branch and implemented Phase 1 training plumbing:
  - `training/doomrl/reward.py`: added `RewardConfig`, `RewardShaper`, `ShapedDoomEnv`, and `SyntheticDoomEnv` / `make_shaped_doom_env` (rewarding exit + health/time bonuses, death penalty, key pickups via `vitals[8:14]`, door opening via explicit counters or `sector_ceiling` delta fallback, unique world-cell exploration, kills, damage dealt/taken, and step penalty).
  - `training/doomrl/vec.py`: added `DummyVecEnv`, `SubprocessVecEnv`, and `make_vec_env` using `multiprocessing.get_context("spawn")` strictly (no `os.fork`), recursive dict-observation batching, auto-reset preserving `final_observation`/`final_info`, and `RemoteWorkerError` propagation.
  - `training/train.py`: added cross-platform CLI (`--map`, `--map-dir`, `--num-envs`, `--total-steps`, `--episode-ticks`, `--seed`, `--device`, `--run-dir`, `--render-buffers`, `--dummy-vec`, `--dry-run`), safe `resolve_device()`, and JSONL metrics logging into `training/runs/`.
  - `training/tests/test_training_phase1.py` & `training/README.md`: added unit/subprocess tests and documented Phase 1 CLI commands.
  - Note: `env/` (`doom_env`) is missing from the repo checkout (`validate.py` reports `doom_env is not installed`), so live ViZDoom runs are blocked until `env/` is restored.
- 2026-11-26: Added repo automation on `pr_to_issue_context_automation`: `.github/workflows/pr-intake.yml` and `.github/scripts/pr_intake.py` (plus `.github/README.md`). Incoming PRs are auto-labelled from the folders their diff touches, mirrored into one idempotent linked issue containing concise change bullets, a patch note against the pre-PR base state, author credit and the full diff; the issue is assigned to the PR author when they are a collaborator. Verified with `python -m py_compile .github/scripts/pr_intake.py`, a YAML parse check, and `python .github/scripts/pr_intake.py --self-test` (all pass).
- 2026-11-26: Integrated Groq (`llama-3.3-70b-versatile`, configurable via `GROQ_MODEL`) into the intake script to produce cleaned-up issue bullets for both the change context and the patch note. PR content is treated as untrusted data in the system prompt; JSON output is validated/clipped with a deterministic fallback if `GROQ_API_KEY` is absent or the API fails. Documented the repository-secret setup in `.github/README.md` and extended `--self-test` to cover the AI payload path. Checks pass locally; a live Groq call could not be exercised because no key is set in this shell.
- 2026-11-26: Smoke-tested the live intake workflow with blank README PR #9. The bot labelled the PR, opened issue #10, credited/assigned the author and embedded the diff, but Groq returned HTTP 403 for the enterprise-only `llama-3.3-70b-versatile` default. Switched the default model to generally available `openai/gpt-oss-20b` in the script, workflow and README so the Groq bullets work on a standard key.
- 2026-11-26: Added `closed` to the intake workflow trigger. On a merged PR the script now finds the matching `[PR #N]` issue, closes it as completed, and posts an idempotent confirmation comment; the original PR link comment also includes `Closes #<issue>`. Closing an unmerged PR is a no-op.

**Phase report** (at phase end)
- Done: `training/doomrl/reward.py`, `training/doomrl/vec.py`, `training/train.py`, `training/tests/test_training_phase1.py`, `training/README.md`.
- Verified by (commands + result):
  - `python -m pytest training/tests -v` -> 8 passed, 1 skipped (`test_mapgen.py` skipped until Om implements `mapgen`).
  - `python training/train.py --dry-run --num-envs 2 --total-steps 32 --episode-ticks 40 --run-name smoke_verify` -> exited 0, logged `metrics.jsonl`, 2 episodes completed, 2 exits.
- Blocked / risks:
  - `env/` directory (`doom_env`) is not present in the repository (likely excluded because `.gitignore` contains `ENV/` on case-insensitive filesystems), so `uv sync`, `validate.py`, and live `doom_env` testing cannot run locally yet.
- Carried into phase 2: Wire `train.py` to `ppo.py` + Krish's `obs.py`/`models.py` once `env/` is restored and Phase 2 begins.

---

## Phase 2 — Learning works

**Log**
- 2026-11-26: Rebased `yash` onto `origin/dev` (`12ed556`, including Arun's `evaluate.py`, Om's `mapgen/`, and Krish's Phase 2 `obs.py`/`models.py` with `RecurrentState(gru, spatial)` ConvGRU + masked entity attention).
- Implemented `training/doomrl/ppo.py`:
  - `PPOConfig`, `compute_gae()` (supporting terminal vs time-limit truncation `final_observation` bootstrapping), `RolloutBuffer` (CPU-stored encoded `(T, B)` tensors + both `gru` and `spatial` `RecurrentState` tensors + `episode_starts` alignment), `save_checkpoint()` / `load_checkpoint()` (atomic `.pt` writes bundling `OBS_NORM_STATS`), and `RecurrentPPO` (truncated-BPTT sequence chunks, clipped policy/value losses, entropy bonus, gradient clipping, KL early stopping, LR annealing).
- Upgraded `training/train.py`:
  - Wired `--mode ppo` (default) alongside `--mode rollout` (Phase 1 compatibility), `--tiers` procedural map generation via `training.mapgen`, `--resume`, `--save-interval`, `latest.pt`/`best.pt`/`ckpt_<step>.pt` checkpointing, and `resolve_device("auto")` CUDA GRU probe (falls back cleanly to CPU if GPU compute capability lacks kernels in the local PyTorch wheel, e.g., RTX 5080 `sm_120` on `cu126`).
- Added `training/tests/test_ppo.py` and updated `training/README.md`.

**Phase report** (at phase end)
- Done: `training/doomrl/ppo.py`, `training/train.py`, `training/tests/test_ppo.py`, `training/README.md`.
- Verified by:
  - `python -m pytest training/tests -v` (after rebasing onto `12ed556` and adapting `ppo.py` to `RecurrentState`) -> `42 passed, 4 skipped` in `20.16s` (the 4 skipped tests are the `doom_env`/`vizdoom`-gated tests in `test_mapgen.py`, `test_models.py`, and `test_ppo.py`).
  - `python training/train.py --dry-run --num-envs 8 --total-steps 50000 --episode-ticks 200 --run-name phase2_smoke_50k` (prior to `RecurrentState` rebase) -> exited `0` (`updates=49`, `total_steps=50176`, `sps=329.7` on CPU, `mean_return=22.20`, `explained_variance=0.9945`, `value_loss=0.0213`, `entropy=0.593`, `latest.pt` & `best.pt` saved).
- Blocked / risks:
  - `env/` (`doom_env`) is still absent from the repo checkout, so live ViZDoom tier 1–2 training and `validate.py` cannot run locally until `env/` is restored.
  - Local `torch==2.14.1+cu126` lacks `sm_120` kernels for RTX 5080 (`resolve_device("auto")` safely falls back to CPU; installing a CUDA 13.x PyTorch wheel or running in the official Docker/RTX 3090 image will restore GPU training).
- Carried into phase 3: Add `intrinsic.py` (RND + forward/inverse curiosity), `curriculum.py` (tier ladder + replay mixing), and tune on live tier 1–4 maps once `env/` is restored.

---

## Phase 3 — Curriculum & curiosity

**Log**
- 2026-11-26: Rebased `yash` onto `origin/dev` (`bc5b8b6`, containing all Phase 2 merges from Krish, Om, Arun, Yash, and CI).
- Implemented `training/doomrl/intrinsic.py`:
  - `RunningMeanStd` (Welford/Chan scalar normaliser with `state_dict`/`load_state_dict` persistence).
  - `RNDModule` (frozen target + trainable predictor over circular-ray + vitals encoder), `DynamicsCuriosityModule` (shared state encoder + inverse action head + forward dynamics head), and `IntrinsicCuriosity` combining normalised RND + forward novelty while masking out cross-episode `done` transitions.
- Implemented `training/doomrl/curriculum.py`:
  - `StageGate`, `CurriculumConfig`, `CurriculumManager`: 5-stage ladder (`warmup -> combat -> exploration -> progression -> gauntlet`) gated by `min_steps`, `max_steps`, rolling `target_exit_rate`, and optional `target_mean_return`, with `replay_mix_prob` (default `0.25`) across previously unlocked tiers and full checkpoint state persistence.
- Extended `training/doomrl/reward.py` (`MultiMapDoomEnv` supporting `set_wad_pool` on `reset()`) and `training/doomrl/vec.py` (`call_each` for per-worker tier pool updates without respawning subprocesses).
- Integrated `IntrinsicCuriosity` and `CurriculumManager` into `training/doomrl/ppo.py` (`RecurrentPPO`, `RolloutBuffer`, `save_checkpoint`/`load_checkpoint`) and `training/train.py` (`--curriculum`, `--curiosity`, `--replay-mix`, `--maps-per-tier`, `--stage-min-steps`, `--stage-exit-rate`, `--int-coef`).
- Added `training/tests/test_phase3.py` and updated `training/README.md`.

**Phase report** (at phase end)
- Done: `training/doomrl/intrinsic.py`, `training/doomrl/curriculum.py`, `training/doomrl/reward.py` (`MultiMapDoomEnv`), `training/doomrl/vec.py` (`call_each`), `training/doomrl/ppo.py`, `training/train.py`, `training/tests/test_phase3.py`, `training/README.md`.
- Verified by:
  - `python -m pytest training/tests/test_phase3.py training/tests/test_ppo.py training/tests/test_training_phase1.py training/tests/test_models.py training/tests/test_mapgen.py -v` -> `60 passed, 4 skipped` in `22.35s` (note: Arun's `training/tests/test_agent.py` currently fails `2/2` on `dev` because `training/export.py` still passes a single tensor instead of `RecurrentState(gru, spatial)` to `DoomActorCritic`).
  - `python training/train.py --dry-run --curriculum --curiosity --num-envs 4 --total-steps 4096 --episode-ticks 200 --stage-min-steps 512 --stage-exit-rate 0.5 --run-name phase3_smoke` -> exited `0`, `curriculum_promotions=4` (reached `gauntlet` with `0.75` current / `0.0625` per earlier tier replay distribution), `rnd_loss=5.16e-11`, `forward_loss=0.00167`, `inverse_loss=3.00`, `latest.pt` & `best.pt` saved.
- Blocked / risks:
  - `env/` (`doom_env`) is still missing from the repo checkout, so live ViZDoom multi-tier training and `validate.py` remain blocked locally.
  - `training/export.py` (owned by Arun) needs updating for `RecurrentState(gru, spatial)` before `test_agent.py` and end-to-end weight export work.
- Carried into phase 4: Full live multi-tier hyperparameter sweeps & checkpoint export once `env/` and `export.py` are updated.

---

## Phase 4 — Release

**Log**
- 2026-11-26: Rebased `yash` onto `origin/dev` (`fb0e3b5`, containing all Phase 3 merges: Om #23, Krish #25, Arun #27, Yash #29).
- Implemented Phase 4 release training & sweep tooling in `training/train.py`:
  - Added `HYPERPARAM_PRESETS` (`balanced`, `high_explore`, `combat_focus`, `fast_smoke`) and `get_preset()` covering `PPOConfig`, `IntrinsicConfig`, `RewardConfig`, and `replay_mix`.
  - Added SHA-256 frozen-suite integrity verification in `discover_tier_pools()` via Om's `training.mapgen.batch.verify_manifest()`.
  - Added `run_config.json` hyperparameter provenance per run and curriculum stage-aware `(stage_idx, mean_return)` `best.pt` checkpoint selection so early `warmup` scores do not overwrite `gauntlet` checkpoints.
  - Added `run_hyperparam_sweep()` + CLI `--preset` / `--sweep` producing ranked `sweep_summary.json` and `sweep_summary.md` reports with winning checkpoint selection.
- Added `training/tests/test_phase4.py` verifying presets, frozen-manifest SHA-256 tamper detection, `run_hyperparam_sweep()`, and end-to-end `best.pt -> training.export.export_policy -> submission.agent.DoomAgent` parity.
- Updated `training/README.md` with Phase 4 sweep and export commands.

**Phase report** (at phase end)
- Done: `training/train.py` (presets, sweep runner, stage-aware `best.pt`, `run_config.json`, frozen-manifest verification), `training/tests/test_phase4.py`, `training/README.md`.
- Verified by:
  - `python -m pytest training/tests -v` -> `72 passed, 5 skipped` in `29.10s` (the 5 skipped tests are gated on `doom_env`/`vizdoom`).
  - `python training/train.py --dry-run --curriculum --curiosity --sweep balanced high_explore combat_focus --num-envs 4 --total-steps 2048 --episode-ticks 200 --stage-min-steps 256 --stage-exit-rate 0.5 --run-name phase4_sweep_smoke` -> exited `0`, all 3 presets promoted to `gauntlet`, winner `high_explore` (`mean_return=21.71`, `exits=128`, `79.6` SPS; `combat_focus` `21.08`; `balanced` `20.32`), wrote `sweep_summary.json` & `sweep_summary.md`.
- Blocked / risks:
  - Live multi-tier ViZDoom sweeps (`--map-dir training/maps/frozen/train`), frozen LFS weight export (`submission/weights/policy.pt`), and `validate.py --docker` must be run on Arun's / Linux trainer environment where `env/` (`doom_env`) and Docker daemon are available.
- Final numbers (per-tier):
  - Synthetic dry-run sweep (`phase4_sweep_smoke`, 2048 steps/preset): `high_explore` `21.71` (`gauntlet`, 128/128 exits) > `combat_focus` `21.08` > `balanced` `20.32`. Export parity (`best.pt -> TorchScript -> DoomAgent.act`) verified in `test_phase4.py`.
