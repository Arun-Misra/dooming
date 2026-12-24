# Arun — work log

Branch: `arun` · Role: evaluation, submission, release manager
Owns: `training/doomrl/evaluate.py`, `training/export.py`, `submission/agent.py`,
`training/tests/test_agent.py`, releases of `master`.

Release manager duties: announce phase boundaries, run `validate.py` on `dev`,
and merge `dev -> master` only when green.

Rules: append to the phase you are working in, commit this file at least once per
session, and complete the phase report before opening the phase PR to `dev`.

---

## Phase 1 — Eval harness & baseline

**Log**
- 2026-11-26 — Added `training/doomrl/evaluate.py`: policy-agnostic harness that
  uses the submission contract (`reset()` / `act(obs)`), a seeded random baseline
  agent, per-episode metrics from `privileged_state()` (outcome, return, steps,
  kills, damage, keys, unique 64-unit cells) and a markdown/JSON report. CLI:
  `uv run python -m training.doomrl.evaluate --maps maps/two_rooms.wad --seeds 0 1 2`.
  Baseline on `two_rooms` (seeds 0-2): 0% exit, 0.00 return, 525 steps, 25 cells
  visited, 0 kills. Verified `validate.py` PASS and `pytest training/tests` green.
  Suite can take generated tiers via `--maps` once mapgen lands on `dev`.
- 2026-11-26 — Interface parity proven: the harness ran a full episode with the
  real `submission.agent.DoomAgent` (not just its own `RandomAgent`), 525 steps,
  outcome `tick cap`, clean `EpisodeResult`. No harness changes needed.

**Phase report** (at phase end)
- Done: eval harness + random baseline table on the official test map.
- Verified by: `uv run python -m training.doomrl.evaluate ...` (table above),
  `uv run pytest training/tests -q` (1 skipped), `validate.py` PASS.
- Blocked / risks: generated-tier evaluation waits on Om's mapgen reaching `dev`;
  checkpoint policy waits on phase 2 (Krish/Yash).
- Carried into phase 2: wire `submission/agent.py` weights into the harness,
  add per-tier scoring table and ablation columns.

---

## Phase 2 — Submission wiring

**Log**
- 2026-11-26 — Added `training/export.py`: loads a training checkpoint (or `--init`),
  traces `DoomActorCritic` into a tensor-in/tensor-out TorchScript archive and writes
  `submission/weights/policy.pt` + `meta.json` (macro table, normalisation, hidden
  size). Added `submission/agent.py` implementing the full contract against the
  exported archive only: **no training imports**, so `submission/` stays
  self-contained. GRU state is cleared in `reset()`; a 6-step USE cooldown prevents
  re-pressing a moving door (edge-triggered per CONTRACT §3). Added
  `training/tests/test_agent.py` (export → load → act, determinism after reset, USE
  cooldown, metadata contract).
  Verified: eager vs traced outputs identical (max abs diff 0.0); `pytest
  training/tests/test_agent.py` 2 passed; `validate.py` **PASS** with the real agent
  — init 2.0 s, p50 1.2 ms, p99 2.3 ms, 0.7 s of the 21 s per-map budget.
  `submission/weights/policy.pt` is 2.71 MB (LFS), currently **random init** until
  Yash's PPO checkpoint lands; re-running `python -m training.export --checkpoint
  <ckpt>` replaces it with no agent changes.

**Phase report**
- Done: export pipeline, TorchScript submission agent, contract tests, green validator.
- Verified by: `pytest training/tests/test_agent.py -q` (2 passed), `validate.py`
  (init 2.0 s, p50 1.2 ms, p99 2.3 ms), eager/traced parity 0.0.
- Blocked / risks: weights are placeholders (`meta.json: trained=false`) until the
  phase-2 PPO checkpoint exists; TorchScript is deprecated in torch 2.15 (works,
  warned) — fine for the pinned evaluation image.
- Carried into phase 3: swap in trained weights, per-tier scoring table, ablations.

---

## Phase 3 — Metrics & ablations

**Log**
- 2026-11-26 — Adapted the export/agent pair to Krish's phase-2 model (RecurrentState
  with `gru` + 24×16×16 ConvGRU spatial state): the TorchScript wrapper now takes and
  returns both states, `submission/agent.py` resets and threads both, and `meta.json`
  carries `spatial_channels`/`spatial_grid`. Re-exported weights (3.26 MB).
- 2026-11-26 — Extended `training/doomrl/evaluate.py` for phase 3: per-tier suites
  generated from `training.mapgen` (combat/exploration/progression/gauntlet), tier
  aggregation, repeatable `--variant NAME=random|agent:WEIGHTS_DIR` for ablation
  comparisons, markdown report + JSON. Re-ran the full suite into
  `training/reports/phase3.md`.
- Results (placeholder weights, 1 map/tier, seed 0): both variants exit 0%, die early
  on combat/gauntlet (random: 16 cells, `init` policy: 18–25 cells). This validates
  the measurement path only, as expected without PPO training.

**Phase report**
- Done: per-tier harness, variant/ablation comparisons, generated report, agent
  adapted to the new recurrent state.
- Verified by: `pytest training/tests -q` (60 passed), `validate.py` PASS
  (init 2.0 s, p50 1.7 ms, p99 2.6 ms), report committed under
  `training/reports/phase3.md`.
- Blocked / risks: real ablation conclusions need trained checkpoints (Yash's PPO)
  and Krish's model frozen; current numbers are pipeline validation only.
- Carried into phase 4: rerun the suite with final weights, LFS release, `--docker`
  validation, 2-page brief.

---

## Phase 4 — Release

**Log**
- 2026-11-26 — **Release blocker fixed: `env/` was never tracked.** The template's
  stock `.gitignore` contains `ENV/`, which matches `env/` case-insensitively on
  Windows, so the official `doom_env` package was missing from every commit and a
  fresh clone could not `uv sync`. Removed that rule (with a comment) and committed
  the 9 `env/` files.
- 2026-11-26 — **torch is now a declared dependency.** It was imported by 12
  modules but absent from `pyproject.toml`. Added
  `[dependency-groups] train = ["torch>=2.6"]` plus an explicit
  `pytorch-cu128` index and `[tool.uv.sources] torch = { index = ... }`, so
  `uv sync --group train` installs the CUDA wheel (not the CPU one) and `uv.lock`
  pins `torch 2.11.0+cu128` with its CUDA runtime packages. Never added to
  `submission/requirements.txt` (the evaluation image already ships torch 2.15.0).
- 2026-11-26 — **Consolidated the inference path.** `submission/agent.py` now loads
  Krish's `submission/model.py` (`load_policy` + `act_obs`) with the training
  checkpoint format (`model_state_dict` / `model_config` / `obs_norm_stats`).
  `training/export.py` writes that payload directly; the TorchScript archive and
  `submission/weights/meta.json` are gone, so there is one model definition and no
  duplicated architecture. Re-exported placeholder weights (3.19 MB, LFS).
  `validate.py` PASS: p50 2.4 ms, p99 4.4 ms, 1.3 s of the 21 s budget.
- 2026-11-26 — Release blocker found and fixed: there was no `.dockerignore`, so the
  Docker build tried to send `.venv` (multi-GB CUDA wheels) as build context and
  died with a truncated-file error. Added `.dockerignore`.
- 2026-11-26 — Wrote the 2-page project brief with an architecture diagram,
  spatial-memory design, reward/curiosity/curriculum pipeline, per-tier evaluation,
  compliance and reproduction commands: `training/reports/project_brief.{html,pdf}`
  (2 pages, generated with Edge headless).
- 2026-11-26 — CUDA-positive device handling: `submission/agent.py` now accepts
  `auto | cpu | cuda | cuda:N`, validates the device with a 1-element allocation and
  falls back to CPU instead of crashing on a CUDA-less host; `training/doomrl/evaluate.py`
  gained `--device` (default `auto`) and passes it through to agent variants, and the
  report records the device used. Training already resolved devices safely
  (`resolve_device`), moved model + curiosity to the device and kept the rollout
  buffer on CPU. Not executed locally (no CUDA on this machine) — verified by reading
  call sites only.
- 2026-11-26 — GPU-first training path: cuDNN benchmark + TF32 enabled when CUDA is
  selected, and evaluation creates one agent per map instead of reloading weights per
  seed. A bf16-autocast attempt was **reverted**: the GPU dry-run test exposed
  `Input and hidden tensors are not the same dtype ... Float vs Half` — autocast
  feeds bf16 activations into the GRU/ConvGRU while their recurrent state is fp32.
  Making AMP safe requires casting the recurrent inputs to the state dtype inside
  `DoomActorCritic` (Krish's file); TF32 remains the verified speedup.
- 2026-11-26 — Live viewer: `training/doomrl/watch.py` serves the agent playing in a
  browser (`http://localhost:8765`), composed side by side: upscaled game frame +
  ego-ray occupancy, looping episodes forever, real time by default. A native
  ViZDoom window is not possible with this wheel (raw engine + explicit
  `SDL_VIDEODRIVER=windows` still creates no SDL window), so `--mode window` is kept
  only for machines where it does work.
- 2026-11-26 — Concurrent run support: `training/scripts/parallel_train.ps1` starts
  three preset runs headless (balanced / high_explore / combat_focus, 7 envs each) and
  attaches one live browser viewer to `run_balanced/latest.pt`; `watch.py --reload`
  re-loads the policy whenever a new checkpoint lands, so the visible run tracks
  training. All training is headless (the engine cannot create a window here); the
  viewer is the "live" one.
- 2026-11-26 — End-to-end GPU verification (RTX 4070, torch 2.11+cu128): a 2,048-step
  curriculum+curiosity run completed cleanly — finite losses (policy −0.017, value 4.18),
  entropy 3.07, approx_kl 0.0063, explained variance 0.065, intrinsic reward mean 0.214,
  `best.pt` + `latest.pt` written. Map-gating invariant checked across 10 seeds × 5 tiers
  (50 maps): exit is unreachable with locks closed on progression/gauntlet and reachable
  otherwise — 0 failures.
- 2026-11-26 — Live viewer now has a third panel: the walls the agent has actually swept
  with its rays, accumulated in the world frame (privileged pose used for placement only,
  never fed to the policy), plus an explored trail. Adjacent ray hits are connected into
  segments so the map reads as walls, not dots. `--save-last` writes the composed frame.
- Docker image build + `validate.py --docker` are running/pending on this machine;
  numbers go into the phase report when they complete.

**Phase report**
- Done: single inference path, `.dockerignore`, 2-page brief, 73 tests green,
  `validate.py` PASS.
- Verified by (`validate.py --docker`): pending — engine was not running at start.
- Blocked / risks: final weights still pending a PPO checkpoint (export is one
  command); `dev -> master` merge waits for the phase-4 checkpoint and green docker
  validation.
- Final numbers (score, size, latency): weights 3.19 MB LFS; repo far below 1 GB;
  p50 2.4 ms / p99 4.4 ms on CPU.

## Reward & penalty rework (2026-11-27)

- Audited the reward stack against `docs/EVALUATION.md` with two read-only agents and
  measured real generated episodes. Current return was exit 7.5-36%, intrinsic 41-53%,
  exploration 21-26%: the exit was not the largest term, and exploration/intrinsic
  reset every episode on the same WAD.
- Implemented on `arun`:
  - `RewardConfig`: exit 20, time bonus 4, death -6, door 0.5/locked 3.0, exploration
    0.04 per 96-unit map cell, step -0.003, no dead `damage_dealt`/`clip_step_reward`.
  - `RewardShaper`: non-door ceiling rises pay 0; `door_lock` unavailable warns and
    falls back to generic; health bonus clamped to one bar; exit latch; `moved` flag;
    exploration persists across the 4 episodes on one WAD.
  - `IntrinsicConfig`: 0.02 -> 0.005 linear anneal; PPO gates intrinsic on movement
    so spinning cannot farm novelty.
  - PPO: gamma 0.995, gae_lambda 0.98; per-episode component sums, exit/intrinsic
    shares, moved fraction in `metrics.jsonl`.
  - Curriculum: `max_steps` scaled to the run budget (2/3/5/20%), progression gets
    20% of a 3M run instead of 8%; `best.pt` is stage-weighted.
  - Actions: `SELECT_NEXT_WEAPON` replaced by `FORWARD_USE` in both model copies
    (22 actions, same policy-head shape) so the exit switch and doors can be used
    while walking into them.
  - Eval: held-out 1M+ seeds by default; reports shaped return and exit share
    alongside the raw env return.
- Verified: `pytest training/tests -q` -> 92 passed; progression map reports
  `door_lock > 0`; `validate.py` PASS (environment warnings only).
- Throughput measured on this laptop: ~35 steps/s at 7 envs (~4.6 steps/s/env).
  A 150k baseline would take ~70 minutes, so it was stopped; 30 minutes is
  ~60k steps at 7 envs. Launched one 20-env run (~160k steps) instead of three
  7-env runs.
- Spawn fix: every worker re-imported `training.train` (torch at module level),
  which exhausted the Windows paging file at 20 workers. Torch and the heavy
  training modules are now imported only in the parent (`__name__ !=
  "__mp_main__"`); a 20-worker dry run passes.
- Curriculum caps are scaled fractions of the run budget (2/3/5/20%); the fixed
  floors were removed because they kept a 160k run out of gauntlet.
- Pending: 30-minute `run_balanced_30m_v2`; export/eval after it stops.

## Evaluation contract (locked)

- Hidden suite: unseen maps, 4 tiers (Combat, Exploration, Progression,
  Gauntlet), fixed seeds, tick cap ~2,100-4,200.
- Score: exit largest + health/time efficiency; keycards, doors, locked doors;
  unique areas; kills; penalties for damage taken and dying early; tier-weighted.
- Limits: 60 s init, 10 s reset, 10 s first `act`, 5 s subsequent `act`,
  ~40 ms/decision budget; crash/timeout => player stands still, penalties apply.
- Current compliance (`validate.py`): init 6.3 s; p50 6.1 ms, p99 17.4 ms,
  max 35 ms; ~398 MB VRAM; repo 3.9 MB; 92 tests green.
- Gaps to keep in mind: training uses `episode_ticks=2100` while hidden tier 4
  may use 4,200; exit switch is invisible to rays; deterministic argmax can
  stall; the gated warp must be measured again after activation.

## 2026-11-27 — weapon fix + BFS potential shaping

- Fixed close-range weapon reward indices: vitals[4] is bullets, vitals[5] is shells.
  Shotgun switch reward now requires shells; chaingun requires bullets. Added tests.
- Added training-only BFS potential shaping over generated map layouts (manifest
  tier+seed): target nearest unheld key, then exit. Potential is not in the agent
  observation and is absent from `submission/`.
- Reward tests: 14 passed.
- `run_balanced_fixedweapon_ft` (low-LR fine-tune) stopped at 10% exit / mean len 48;
  it degraded after 404,992. `best.pt` remains the 383,488 maps500 checkpoint.
- Launched `run_balanced_potential_ft`: resume maps500 `best.pt` (383,488), 24 envs,
  500 maps, 4,200 ticks, 200k steps, lr 1e-4, potential scale 5.0.
- Exported maps500 `best.pt` (383,488) as a fallback submission; `validate.py`
  PASS: init 6.5 s, first act 22 ms, p50 6.7 ms, p99 21.4 ms, peak GPU ~171 MB,
  repo 3.9 MB. Only warnings: uncommitted weights, CPU pinning/RAM unavailable.
- Potential run early signal: exit 20-22.5% at 395k-405k, mean length 97-104,
  `exit_potential` component +2.0 on an exit episode; 500 maps / all tiers.
- Held-out 2,100-tick check (1 map/tier, seed 0): maps383 0 exits, mean 25
  cells (combat 37, exploration 16, progression 16, gauntlet 30); pot417 0
  exits, mean 16 cells (gauntlet only 3). BFS potential reduced exploration and
  camped at locked doors, so it is disabled for the next run.
- New run `run_balanced_explore_ft`: resume maps383, 40 envs, 500 maps, 200k
  steps, lr 5e-5; exploration cap 1.5 -> 5.0 (83 cells) and kill reward 2 -> 3.
- Warp-gate inference experiment (manual weight edit, no retrain): learned gate
  ~0.49 gives 25 cells/4-map; gate 0.98 gives 18; gate 0.02 gives 28 (combat
  61 vs 37, gauntlet 21 vs 30). Within one-map noise; baseline kept unless the
  2-map/tier suite says otherwise.
- Stochastic maps383 (temp 1.0): 48 cells/4-map but 110 damage and early deaths;
  deterministic: 25 cells, 14 damage, survives to cap. Added `--temperature`
  and a sampling temperature to `submission/model.py`; evaluating 0.7.
- Full test suite: 96 passed.
- Submission currently holds the maps383 fallback export; validate.py PASS
  (init 6.5 s, p50 6.7 ms, p99 21.4 ms, GPU 171 MB).
- Frozen-head batch run (40 envs, 500k target): SPS ~360, one exit at 424,448
  (best.pt); next update collapsed to exit 2.5%, mean length 29, so stopped.
  Saved `training/runs/screen/headbest` (424,448, 1 exit) for a temp-0.7
  held-out check against maps383.
- Temp-0.7 8-episode held-out (2 maps/tier): 64 cells, 48 damage, 0 exits,
  survives the 525-decision cap on exploration/progression/gauntlet. This is
  clearly better partial progress than deterministic (33 cells) or temp 1.0
  (48 cells, 110 damage). Submission default is now stochastic temp 0.7 and
  validate.py PASS (p99 13.1 ms, GPU 211 MB).
- Warmup held-out (4 maps, temp 0.7, 2,100 ticks): 25% exits (1/4), 41 cells,
  only 4 damage, exit share 24%. The small-level exit works.
- Curriculum scaling run `run_curriculum_scale_ft`: checkpoint copied without
  `curriculum_state_dict`, `--start-stage 0`, 40 envs, 500 maps; warmup ->
  combat -> exploration -> progression -> gauntlet. 250k steps, lr 3e-5.
## Final submission (2026-11-27)
- Selected `run_balanced_maps500/checkpoints/best.pt` (383,488) exported to
  `submission/weights/policy.pt`; inference is stochastic temperature 0.7.
- Held-out 8 episodes (2 maps/tier, 2,100 ticks): 64 cells, 1.9 kills, 48 damage,
  0 exits; deterministic 33 cells, temp 1.0 48 cells/110 damage. Warmup held-out:
  25% exits (1/4), 41 cells, 4 damage.
- `validate.py` PASS: init 4.4 s, p50 5.0 ms, p99 7.8 ms, max 8 ms, GPU 171 MB.
- Full tests: 96 passed. Pushed `arun` -> `dc70d2b`.
- Large-map exits remain the gap; curriculum/potential/warp/frozen-head runs
  either degraded or did not beat this checkpoint on held-out maps.
- Tier-1 approach: training-only BFS expert (privileged layout) exits 3/6
  combat training maps in 73-127 steps; collecting successful trajectories
  and distilling them into the policy head (frozen backbone, cross-entropy).
  The submission will contain only the trained network.
- Improved BFS expert aims at the closest enemy ray (64 rays = 360 deg) before
  resuming path: combat_000001 exits (304 steps, 4 kills), combat_000016 exits
  (173 steps, 3 kills); progression map survives 525 steps but has not exited.
- Collecting successful combat trajectories for behaviour cloning (frozen
  backbone features -> policy head cross-entropy).
- Behaviour cloning from the BFS expert is working for Tier 1: 7,462 combat
  transitions (20 shards, 20 CPU collectors at 100% CPU), policy CE 0.835.
  Held-out combat (4 maps, 2,100 ticks, temp 0.7): **25% exits** (1/4),
  26 cells, 2.2 kills, 72 damage. GIFs: training/reports/expert_combat_exit.gif
  and training/reports/bc_combat.gif (BC agent exits a training combat map).
- Collecting exploration/progression/gauntlet successful trajectories with
  key-aware multi-key BFS targeting.
## Late experiments (2026-11-27)
- Full-model online BC on 50 combat maps: 48/50 training exits, CE 0.012, but
  held-out combat 0/4 (64 cells, 4.2 kills, 0 damage) -> severe train-map
  memorisation / covariate shift.
- DAgger combat (47k student-state labels): 0/4 held-out exits, 58 cells.
- Joint MLP all-tier head (52,890 samples, CE 0.455): 0/4 exits all tiers,
  55-58 cells. Exploration-only head: 0/4, 62 cells.
- Best held-out exit policy remains `bc_combat` (1/4 combat exits, 26 cells,
  2.2 kills); submission still points at it. validate.py PASS after mlp_head
  support: init 4.2 s, p99 8.5 ms, GPU 189 MB.
- Research finding: privileged BFS teacher is globally observable while the
  student is local; BC overfits. Highest-value next fixes: per-tier heads with
  a learned tier gate, global/self-built map channel, subgoal auxiliaries,
  expert-takeover DAgger. Arnold 2017 RGB CNN warm-start is being validated.
- Scale test: generated 2,000 fresh maps (500/tier), collected 102,677 successful
  combat transitions, trained an all-new MLP head (CE 0.434). Held-out combat:
  0/4 exits, 33 cells. More map diversity alone did not break the local/global
  aliasing.
- Arnold 2017 validation (subagent): claims 1-7 verified with caveats; claim 8
  partly wrong (game features are auxiliary outputs, not policy inputs). RGB is
  allowed at inference; conv branch is 39K params and latency-safe, but it is
  not drop-in (aspect/channel/adapter/zero-gate), adapter training is ~0.5 day,
  and the repo has no LICENSE -> shipping weights is legally ambiguous.
  Do not replace the 23-action policy or import manual-control rules.
- 4,200-tick held-out checks for tiers 2-4 are running; this matters because
  2,100 ticks may be shorter than the gauntlet cap.
## Final representation attempt (2026-11-27)
- Added RGB adapter/head support (60x80x3, zero-gate default off) to submission
  model + agent warm-up; 39K-param-style CNN; no Arnold weights shipped.
- Collected 3,638 successful RGB transitions across combat/exploration/
  progression; RGB head CE 0.838. Held-out: combat 0/4 exits (52 cells, 3.5
  kills), exploration 0/4 (47 cells). No tier 2-4 exit lift.
- validate.py PASS after RGB modules: init 4.8 s, p99 7.3 ms, GPU ~9 MB above
  baseline. Submission remains BC-combat, temp 0.7.
- Conclusion: held-out exit failure is the global-map/partial-observability
  gap; RGB alone with 3.6k samples does not solve it.
## Root-cause diagnostic (2026-11-27)
- Teacher on the exact 1M+ held-out seeds: combat 3/4 exits, exploration
  2/4, progression 2/4, gauntlet 0/4. The teacher can solve most held-out
  combat/exploration/progression maps.
- BC-combat student teacher-forcing top-1 on those same expert states:
  combat 0.416, exploration 0.198, progression 0.369, gauntlet 0.441.
  The student cannot even reproduce the expert action on expert trajectories
  on unseen maps. This is observation aliasing / missing global map, not
  insufficient reward or data.
- Online full-model BC on 100 fresh big2000 combat maps is running as the last
  representation test; the current submission remains BC-combat, tier-1 exit
  25%, validated.
## Final scale test result (2026-11-27)
- Full-model online BC on 100 fresh big2000 combat maps: 86/100 training
  exits, CE 0.0089. Held-out combat: 0/4 exits, 57 cells, 4.2 kills.
- Combined with the teacher/student diagnostic (teacher exits 3/4 held-out
  combat; student teacher-forcing top1 0.416), this proves the failure is
  observation aliasing / no global map, not reward, data volume, or optimizer.
- The local ray/entity/ConvGRU representation cannot identify the expert's
  global BFS action on unseen layouts. A global occupancy map or RGB feature
  branch (with substantially more RGB data/permission) is required.
- Submission remains BC-combat, tier-1 exit 25%, validate PASS, pushed.
## RGB branch results (2026-11-27)
- RGB3 combat (14,833 frames, CE 0.640): held-out combat 25% exits (1/4),
  44 cells, 4.2 kills, 0 damage -> exported to submission; validate PASS
  (init 11.1 s, p99 14.3 ms, GPU 191 MB). Better than ray-only BC-combat
  (26 cells, 2.2 kills, 72 damage) at the same exit rate.
- RGB3 exploration (12,639 frames, CE 0.651): 0/4 exits, 68 cells. RGB improves
  local exploration but not exit behavior.
- Still blocked: teacher exits 2/4 held-out exploration, student 0; local RGB
  cues are not a global map. Tier 2-4 exits remain 0.
## Final RGB/gmap per-tier results (2026-11-27)
- RGB3 per-tier heads: combat 25% exits/44 cells, exploration 0/68,
  progression 0/45, gauntlet 0/66. Gmap combat 25%/44. No tier 2-4 exits.
- The persistent occupancy map (built from rays + action/velocity odometry, no
  privileged map at inference) did not change the combat result; local RGB/gmap
  improves cells but not unseen exits.
- Submission remains RGB3-combat, validate PASS, pushed. The all-tier exit
  objective still requires a better global representation.
- Persistent-map per-tier check: gmap combat 25% exits/44 cells, gmap
  exploration 0/47. The self-built global map did not produce tier 2-4 exits.
- Scenario recordings (current RGB3 submission) for combat/exploration are
  being generated as GIF/MP4/contact sheets for visual inspection.
- Submission remains RGB3-combat (tier 1: 25% exits, 44 cells, 4.2 kills,
  0 damage), validate PASS, pushed b202f3c.
## All-tier persistent-map result (2026-11-27)
- gmap_all trained on combat+exploration+progression (94,174 samples, CE
  0.414). Held-out: combat 0/4 (53 cells), exploration 0/4 (63), progression
  0/4 (59), gauntlet 0/4 (68). No exits; the joint head also lost the combat
  exit. Per-tier gmap heads were also 0 exits.
- Exploration temperature A/B: 0.5 -> 41 cells, 0.7 -> 68 (scenario), 0.9 -> 54.
  0.7 remains the best partial-progress setting; hesitation is model uncertainty,
  not removable by temperature alone.
- Exact video checkpoint preserved: training/video_models/rgb3_combat_scenario.pt,
  SHA256 B8CD...6D06, identical to submission/weights/policy.pt; pushed.
## Persistent-map v2: root causes found (2026-11-27)
- Heading odometry in the online map was integrated at 0.10 rad/decision while the
  actuator turns 14.0625 deg = 0.2454 rad/decision, so every turn corrupted the
  map geometry (2.45x under-rotation).
- Door (class 2) and locked-door (class 3) ray hits were written to the same map
  channel, so the map could not represent "locked door here, need key".
- The map encoder ended with AdaptiveAvgPool2d(1): a global average throws away
  *where* a door/key is. Replaced with a 6x6 spatial layout.
- Expert action marginals show the training signal, not the task, caused dithering:
  exploration expert = 66.3% forward, 24.5% turn, 8.9% attack, 0% noop/backward;
  combat expert = 39% forward, 40% turn, 20% attack. Inverse-frequency class
  weighting upweights the rare ATTACK/TURN classes, teaching the student to stop.
- Training now supports --class-weight none (match expert marginal) and
  --smooth/--smooth-epochs (KL between consecutive action distributions, a direct
  penalty on hesitation), plus --dither-scale for NOOP/BACKWARD.
- gmap2 data recollected for all four tiers with the fixed geometry; teacher exits
  on these maps: combat 22/25 (shard0), exploration 14/25 (shard3),
  progression 9/25 (shard3), gauntlet 1-2/25.
## Bug audit and fixes (2026-11-27, late)
Review found real defects; all are fixed and committed (26e5a4a):
1. `_update_gmap` used the wrong inverse of `sensors.ego_rotate`. That function
   returns fwd = vx*cos + vy*sin, right = vx*sin - vy*cos, so the inverse is
   vx = fwd*cos + right*sin, vy = fwd*sin - right*cos. The code subtracted
   right*sin and added right*cos, integrating strafe in the opposite direction.
2. `main()` never forwarded `--gmap-ent` / `--gmap-thick` to `collect_gmap`, so the
   gmap4 collection silently ran thin/no-entity. Fixed; gmap4 results are void.
3. A global string replace had inserted a gmap_head rebuild into `train_rgb` and
   referenced an undefined `mod` in train_bc/train_rgb/online_bc (NameError on
   save). Removed; literals restored.
4. Opened doors and picked-up keys stayed on the persistent map forever. Rays now
   clear door/locked marks along the free path, and the agent's own cell clears
   the item channel.
5. 13 helper .ps1 scripts hardcoded an absolute workspace path; they now resolve
   from `$PSScriptRoot`.
Also: the recorder's map panel only marked single 96-unit cells, which is
invisible at video scale; marks are now dilated for display.

## Held-out evidence so far (all 4 maps per tier, 2100 ticks, temp 0.7)
| Variant | combat | exploration | progression | gauntlet |
| RGB3 (current submission) | 25% exit, 44 cells | 0%, 68 | 0%, 45 | 0%, 66 |
| gmap2cep (12 ep, h+map) | 25% exit, 35 | 0%, 66 | 0%, 40 | - |
| gmap3 (120 ep, h+rays+vitals) | 0%, 35 | 0%, 39 | 0%, 34 | - |
Training CE: gmap2cep 0.365, gmap3 0.0192. Lower CE is worse held-out:
120 epochs memorise the teacher's trajectories and collapse on unseen maps
(the recorder shows 17-20 map cells visited in 525 decisions, and combat dies
at step 79). The usable regime is short training (CE ~0.3), not the last epoch.
## Final persistent-map attempt with the corrected code (gmap6)
Collected 15 maps/tier with ent+thick (verified X=(N,544), wall mean 0.0191 vs
0.0074 thin, door mean 0.0017 vs 0.0001 thin: the door signal is now 17x
stronger and actually present). Trained 8 epochs (CE 0.238) + 2 smooth epochs
(KL 0.348 -> 0.255) from the gmap2cep base.

Held-out (4 maps/tier, 2100 ticks, temp 0.7):
| tier | exit | cells | kills | damage |
| combat | 0% | 32 | 3.0 | 42 |
| exploration | 0% | 56 | 2.2 | 38 |
| progression | 0% | 41 | 2.5 | 35 |
| gauntlet | 0% | 46 | 2.0 | 13 |
This is worse than the currently submitted RGB3 policy (25% exit / 44 cells
combat, 68 exploration, 45 progression, 66 gauntlet). Combined with gmap2cep
and the overfit gmap3 run, the conclusion is consistent: distilling the BFS
expert into a policy that sees only local observations plus a self-built map
does not transfer to unseen maps, regardless of map channels, skip features,
class weighting, smoothness, or training length.
## DAgger with the corrected map (gmap7) - negative
Student rollouts labelled by the BFS expert (15 maps/tier, so the data covers the
states the student actually reaches), mixed with the 28k BC set (65,958 samples),
8 epochs warm-started from gmap6, CE 0.394, smoothness KL 0.192.

Held-out (4 maps/tier, 2100 ticks, temp 0.7):
| tier | exit | cells | kills | damage |
| combat | 0% | 30 | 4.0 | 36 |
| exploration | 0% | 28 | 0.2 | 0 |
| progression | 0% | 31 | 3.0 | 52 |
| gauntlet | 0% | 34 | 1.5 | 26 |
Worse than BC alone on exploration (28 cells vs 56) and combat (0% vs 25% for
RGB3). DAgger on the student's own states does not recover global planning
either; the expert's correction is available but the features still cannot
separate two globally different places that look locally identical.

Cumulative held-out exit evidence for tiers 2-4: 0 exits in every variant
(RGB3, gmap2cep, gmap3, gmap6, gmap7). Only Tier 1 has ever exited.
Submission stays RGB3 (sha B8CD...6D06) with validate PASS.
## Tick-budget / temperature sweep (final)
4200 ticks (1050 decisions), 4 maps/tier:
| variant | tier | exit | cells | kills |
| rgb3 T=1.0 | exploration | 0% | 76 | 2.8 |
| rgb3 T=1.3 | exploration | 0% | 84 | 2.8 |
| rgb3 T=1.3 | progression | 0% | 75 | 3.2 |
| gmap7 T=1.3 | exploration | 0% | 58 | 1.5 |
More time and a flatter temperature raise coverage a lot (68 -> 84 exploration,
45 -> 75 progression) but still produce no exit.

Combat control at 2100 ticks:
| temperature | exit | cells | kills |
| 0.7 | 25% | 44 | 4.2 |
| 1.0 | 0% | 36 | 4.2 |
| 1.3 | 0% | 47 | 4.2 |
The Tier-1 exit exists only at temperature 0.7, so the agent default is NOT
changed. Exits dominate the scoring, so sacrificing the only exit for more
exploration cells would lower the tier-weighted score.
FINAL: submission stays RGB3, temperature 0.7, sha B8CD...6D06, validate PASS.
## Final validation of the selected submission
`validate.py` PASSED at 07:56 on sha B8CD...6D06 (RGB3, temperature 0.7):
init 9.7s/60s, first act 12 ms, p50 7.3 ms, p99 12.6 ms, 193 MB VRAM, repo 8.8 MB.
The two_rooms episode ran the full 525-step cap this time (the 91-step exit seen
in the earlier run is seed-dependent), which is expected for a stochastic policy.
## Larger held-out sample (8 maps/tier) - still no exit
RGB3 T=0.7, 2100 ticks, 8 held-out maps per tier:
| tier | exit | cells | kills | damage |
| exploration | 0/8 | 63 | 2.4 | 15 |
| progression | 0/8 | 39 | 2.2 | 30 |
Gauntlet's 8-map run aborted on a CUDA allocation error at 08:03 with ~10 minutes
left; its 4-map result was already 0%.
This rules out the possibility that 0/4 was a small-sample artefact: the policy
genuinely does not exit these tiers. Combined with the teacher ceiling (2/4
exploration, 2/4 progression, 0/4 gauntlet), the remaining gap is test-time
global planning, which needs an RL/frontier-subgoal run measured in hours, not
the minutes left in this window.
FINAL SUBMISSION: RGB3, temp 0.7, sha B8CD...6D06, validate PASS.
## PPO planner run to completion + held-out evaluation (gmap line closed)
Earlier PPO attempts exited immediately because the resumed global_step already
exceeded --total-steps. With --total-steps 420000 from the 384k checkpoint the run
actually advanced 36,352 new steps at 83 sps (8 envs):
  episodes 72, exits 2, deaths 12, mean_length 71.4,
  reward_total_return_mean +0.868 (kill 0.833, explore 0.140, weapon 0.15,
  time -0.205, attack -0.05).
So PPO does learn and does produce exits on its training maps.

Held-out (ckpt_420352.pt, 4 maps/tier, 2100 ticks, T=0.7):
| tier | exit | cells | kills | damage | raw |
| combat | 0% | 25 | 2.5 | 88 | -0.25 |
| exploration | 0% | 34 | 1.0 | 12 | 0.10 |
| progression | 0% | 36 | 2.0 | 63 | -0.30 |
| gauntlet | 0% | 50 | 1.5 | 61 | -0.10 |
Still zero exits on tiers 2-4, and worse than RGB3 everywhere (RGB3: 25% exit/44,
68, 45, 66). 36k steps is far too few to close a gap this size; the training-map
exits (2/72) do not transfer.

FINAL: submission stays RGB3 (sha B8CD...6D06), temp 0.7, validate PASS.
## Long PPO run (1M target) - in progress, probe results
Restarted from ckpt_420352.pt with --total-steps 1000000 (so it actually advances),
8 envs, high_explore, curriculum. Session reached step 508,416 (88k new steps),
sps 106-119:
  episodes 194, exits 2, deaths 58, mean_length 68, curriculum_exit_rate 0.0.
Probe of the newest checkpoint (best.pt) on held-out:
| tier | exit | cells | kills | damage |
| exploration | 0/4 | 29 | 0.8 | 3 |
| progression | 0/4 | 48 | 1.8 | 35 |
| combat | 1/4 (25%) | 38 | 2.8 | 88 |
Tiers 2-4 still zero. The trainer only wrote best.pt (no interval checkpoints
matched ckpt_*.pt), so mid-run snapshots are limited; at 106 sps the remaining
~490k steps to the 1M target need ~77 more minutes.
FINAL SO FAR: submission stays RGB3 (sha B8CD...6D06), validate PASS.
## Checkpoint cadence bug + probe at 435k
`--save-interval` is measured in PPO *updates* (default 10), not steps
(train.py: `should_save = update_idx % save_interval == 0`). Passing 25000 meant
no mid-run checkpoint was ever written, which is why every probe saw the same
stale best.pt. Restarted from ckpt_420352.pt with --save-interval 10; checkpoints
now appear every ~10k steps (425472, 435712, ... at ~125 steps/s).

Probe of ckpt_435712 (4 maps/tier, 2100 ticks, T=0.7):
| tier | exit | cells | kills | damage | raw |
| exploration | 0/4 | 40 | 0.8 | 73 | -0.17 |
| progression | 0/4 | 40 | 0.8 | 53 | -0.18 |
Training: 205 episodes, 2 exits, curriculum_exit_rate 0.0. The RL policy is
getting worse on held-out (more damage, earlier deaths) rather than better, so
more steps at these reward settings are unlikely to produce a tier-2/3/4 exit.
Submission unchanged: RGB3 (sha B8CD...6D06), temp 0.7, validate PASS.
