# Training

Put your training pipeline here: environment setup, reward shaping, curriculum, model code, logs.
Judges review this folder during manual review.

You may modify the engine, maps and game variables freely **for training**. Evaluation always uses
the vanilla engine through the official `doom_env` wrapper, so train on `doom_env` observations.

## Current scaffold

```
training/
├─ train.py       phase 1: CLI entry point + rollout/logging plumbing (--dry-run supported)
├─ mapgen/        phase 1: procedural WADs (maze -> rooms/doors/keys -> multi-sector PWAD)
├─ doomrl/        phase 1-3: reward.py, vec.py (done); encoders, model, PPO, curriculum (pending)
└─ tests/         pytest; unit tests for training plumbing + skipped phase-1 mapgen spike
```

Nothing under `training/` is shipped or imported at evaluation time.

## Commands

```bash
uv sync
uv run pytest training/tests -q     # training checks
uv run python validate.py           # submission contract + latency

# Phase 1 training CLI smoke checks
python training/train.py --dry-run --num-envs 2 --total-steps 64 --episode-ticks 40
python training/train.py --map maps/two_rooms.wad --num-envs 8 --total-steps 1024
```

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | baseline validator, notices, gitignore | done |
| 1 | `doomrl/reward.py`, `doomrl/vec.py`, `train.py`; `mapgen/` | training plumbing done; `mapgen/` stubs |
| 2 | `doomrl/`: obs encoding, model, ego-grid memory, recurrent PPO | not started |
| 3 | `doomrl/`: curiosity, curriculum, eval | not started |
| 4 | `export.py` + `submission/` inference wiring | not started |

Design rationale and the integration decision (why MazeExplorer's ACS/`acc` path
is dropped) are in the workspace-level `devforge-mazeexplorer-plan.md`, outside
this repository.
