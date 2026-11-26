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
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 3:

---

## Phase 3 — Curriculum & curiosity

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
- Final numbers (per-tier):
