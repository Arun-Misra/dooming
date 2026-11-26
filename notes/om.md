# Om — work log

Branch: `om` · Role: procedural maps (macOS, cross-platform owner)
Owns: `training/mapgen/**`, `training/tests/test_mapgen.py`, platform
compatibility of training entry points.

macOS reminders: no `os.fork`, no `/proc`, no `sched_setaffinity`, use `pathlib`,
`pytest.importorskip("vizdoom")` for tests that need the engine.

Rules: append to the phase you are working in, commit this file at least once per
session, and complete the phase report before opening the phase PR to `dev`.

---

## Phase 1 — Maps & plumbing

**Log**
-

**Phase report** (at phase end)
- Done:
- Verified by (commands + result):
- Blocked / risks:
- Carried into phase 2:

---

## Phase 2 — Map batches & randomisation

**Log**
-

**Phase report**
- Done:
- Verified by:
- Blocked / risks:
- Carried into phase 3:

---

## Phase 3 — Tier-4 gauntlet & map suite freeze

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
- Final numbers (generation perf, suite size):
