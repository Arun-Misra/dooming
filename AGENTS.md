# AGENTS.md — working rules for this repository

Read `CONTEXT.md` first. It contains the project knowledge (contract, architecture,
phases, gotchas). This file contains the **rules of collaboration**.

Follow `@karpathy-guidelines` (also mirrored in `.agent`): think before coding,
simplest possible change, surgical edits, verifiable goals.

---

## 1. Who owns what (no overlap)

| Owner | Branch | Owns (exclusive write access) |
| --- | --- | --- |
| **Yash** | `yash` | `training/doomrl/ppo.py`, `reward.py`, `intrinsic.py`, `curriculum.py`, `vec.py`; `training/train.py`; `training/README.md` |
| **Om** (macOS) | `om` | `training/mapgen/**`; `training/tests/test_mapgen.py`; platform compatibility of training entry points |
| **Krish** | `krish` | `training/doomrl/obs.py`, `models.py`; `submission/model.py`; `training/tests/test_models.py` |
| **Arun** | `arun` | `training/doomrl/evaluate.py`; `training/export.py`; `submission/agent.py`; `training/tests/test_agent.py`; release of `master` |

**Shared, PR-only files** — nobody edits directly on their branch:
`.agent`, `AGENTS.md`, `CONTEXT.md`, `.gitignore`, `.gitattributes`,
`THIRD_PARTY_NOTICES.md`, `pyproject.toml`, `env/**`, `docs/**`, `maps/**`,
`validate.py`. Propose the change in a PR to `dev`; Yash and Arun approve.

Rules:

- Never edit a file owned by someone else. If you need a change there, open a PR
  comment or ask in the group chat; the owner makes the edit.
- Never add new dependencies without telling Yash; training-only deps go in the
  `train` dependency group, never in `submission/requirements.txt`.
- If you believe a file must move between owners, propose it in `CONTEXT.md` via
  PR first, then act.

---

## 2. Git workflow (everyone, every day)

One-time setup on your machine (the repository has no remote yet):

```bash
git remote add origin git@github.com:<org>/<repo>.git
git fetch origin
```

Then:

```bash
git switch <your-branch>
git pull --rebase origin <your-branch>   # start of session
# ... work ...
git add -A && git commit -m "<area>: <what changed>"
git push origin <your-branch>            # end of session, at minimum daily
```

- Branch model: `master` = what gets submitted, `dev` = integration, four feature
  branches. **Never commit to `master` or `dev` directly.** Merge only via PR
  `your-branch -> dev`, and `dev -> main` only when `validate.py` is green.
- Rebase your branch on `dev` before every PR: `git fetch && git rebase origin/dev`.
- Small, frequent commits beat one big commit. Push before you stop working.
- Never force-push a branch someone else may have pulled. Never rewrite `dev`/`master`.
- Do not commit generated artifacts: `training/maps/`, `training/runs/`,
  `training/data/`, `__pycache__`, `.venv`. Weights only via Git LFS (`*.pt`).

---

## 3. Your work log (mandatory)

Every person keeps exactly one log file: `notes/<your-name>.md`
(`notes/yash.md`, `notes/om.md`, `notes/krish.md`, `notes/arun.md`).

- Write in it **while working**, not at the end. Commit it "every now and then" —
  at least once per work session, with your normal commits.
- The file has four pre-created phase sections. Fill the section you are in as you
  go: what you changed, why, how you verified it, what is blocked, what is next.
- **At the end of every phase**, complete that phase's *Phase report* block and
  open a PR to `dev` titled `phase <N>: <your-name>`. Reporting is not optional and
  not verbal: if it is not in your notes file, it did not happen.

---

## 4. Phases (4 total, everyone reports each one)

| Phase | Goal | Exit criterion |
| --- | --- | --- |
| 0 | Scaffold, repo, tooling | `validate.py` PASS on random baseline (done) |
| 1 | Maps + plumbing | generated tier-3 map loads; sensors see key/locked-door/exit; obs+model forward pass runs on fake data |
| 2 | Learning works | recurrent PPO trains on tier 1-2; submission agent loads weights and passes `validate.py` |
| 3 | Curriculum + curiosity | tier ladder with replay mixing; held-out per-tier metrics; ablations |
| 4 | Release | final run, frozen weights via LFS, `validate.py --docker` PASS, 2-page brief |

Phase boundaries are announced by Arun. Do not start phase N+1 work before its
boundary; finish your reporting for phase N first.

---

## 5. Definition of done for any change

1. Your own tests pass: `uv run pytest training/tests -q`.
2. The submission contract still holds: `uv run python validate.py`.
3. Your `notes/<name>.md` entry is written and committed.
4. No file outside your ownership changed (`git diff --stat origin/dev...`).

---

## 6. Hard project invariants (break these and the entry is disqualified)

- Observation/action contract in `docs/CONTRACT.md` is frozen; never change `env/`.
- `submission/` is self-contained: only `torch`, `numpy` and files inside it.
- Actions must come from trained parameters: no rule trees, no `A*`/Dijkstra, no
  `atan2` aimbots, no privileged state at inference.
- Evaluation is offline, read-only, one CPU thread, 2 GB VRAM, 40 ms/decision,
  repo <= 1 GB. Every change must keep `validate.py` green.
- Do not hardcode anything platform-specific into `submission/`.
