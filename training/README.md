# Training

Put your training pipeline here: environment setup, reward shaping, curriculum, model code, logs.
Judges review this folder during manual review.

You may modify the engine, maps and game variables freely **for training**. Evaluation always uses
the vanilla engine through the official `doom_env` wrapper, so train on `doom_env` observations.

## Current scaffold

```
training/
├─ mapgen/        phase 1: procedural WADs (maze -> rooms/doors/keys -> multi-sector PWAD)
├─ doomrl/        phase 2-3: encoders, model, PPO, rewards, curriculum (see its README)
└─ tests/         pytest; the phase-1 spike is skipped until mapgen exists
```

Nothing under `training/` is shipped or imported at evaluation time.

## Commands

```bash
uv sync
uv run pytest training/tests -q     # training checks
uv run python validate.py           # submission contract + latency
```

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | baseline validator, notices, gitignore | done |
| 1 | `mapgen/`: maze, layout (tiers), vanilla PWAD writer | stubs |
| 2 | `doomrl/`: obs encoding, model, ego-grid memory | not started |
| 3 | `doomrl/`: PPO, rewards, curiosity, curriculum, eval | not started |
| 4 | `export.py` + `submission/` inference wiring | not started |

Design rationale and the integration decision (why MazeExplorer's ACS/`acc` path
is dropped) are in the workspace-level `devforge-mazeexplorer-plan.md`, outside
this repository.
