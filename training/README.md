# Training

Put your training pipeline here: environment setup, reward shaping, curriculum, model code, logs.
Judges review this folder during manual review.

You may modify the engine, maps and game variables freely **for training**. Evaluation always uses
the vanilla engine through the official `doom_env` wrapper, so train on `doom_env` observations.

## Current scaffold

```
training/
├─ train.py       phase 1-2: CLI entry point (recurrent PPO + rollout plumbing, --dry-run, --tiers)
├─ mapgen/        phase 1: procedural WADs (maze -> rooms/doors/keys -> multi-sector PWAD)
├─ doomrl/        phase 1-3: obs.py, models.py, reward.py, vec.py, ppo.py, evaluate.py (curiosity/curriculum pending)
└─ tests/         pytest; unit tests for mapgen, models, reward, vec, ppo, and CLI
```

Nothing under `training/` is shipped or imported at evaluation time.

## Commands

```bash
uv sync
uv run pytest training/tests -q     # training checks
uv run python validate.py           # submission contract + latency

# Phase 2 recurrent PPO training
python training/train.py --tiers warmup combat --num-maps 16 --num-envs 8 --total-steps 50000
python training/train.py --dry-run --num-envs 8 --total-steps 50000 --run-name phase2_smoke_50k
python training/train.py --mode rollout --dry-run --num-envs 2 --total-steps 64 --episode-ticks 40
```

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | baseline validator, notices, gitignore | done |
| 1 | `mapgen/`, `doomrl/obs.py`, `models.py`, `reward.py`, `vec.py`, `evaluate.py`, `train.py` | done |
| 2 | `doomrl/ppo.py` (recurrent PPO + GAE + checkpoints) + `train.py` PPO loop | done (`ppo.py`, `train.py`); model/submission wiring ongoing |
| 3 | `doomrl/`: curiosity (`intrinsic.py`), `curriculum.py`, per-tier eval | not started |
| 4 | `export.py` + `submission/` inference wiring | not started |

Design rationale and the integration decision (why MazeExplorer's ACS/`acc` path
is dropped) are in the workspace-level `devforge-mazeexplorer-plan.md`, outside
this repository.
