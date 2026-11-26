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
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 3:

---

## Phase 3 — Metrics & ablations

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
- Verified by (`validate.py --docker`):
- Blocked / risks:
- Final numbers (score, size, latency):
