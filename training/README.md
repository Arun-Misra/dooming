# Training

Put your training pipeline here: environment setup, reward shaping, curriculum, model code, logs.
Judges review this folder during manual review.

You may modify the engine, maps and game variables freely **for training**. Evaluation always uses
the vanilla engine through the official `doom_env` wrapper, so train on `doom_env` observations.

## Current scaffold

```
training/
├─ train.py       phase 1-3: CLI entry point (PPO + curriculum ladder + curiosity, --dry-run, --tiers)
├─ mapgen/        phase 1-2: procedural WADs, batch generator & held-out suite
├─ doomrl/        phase 1-3: obs.py, models.py, reward.py, vec.py, ppo.py, intrinsic.py, curriculum.py, evaluate.py
└─ tests/         pytest; unit tests for mapgen, models, reward, vec, ppo, curiosity, curriculum, and CLI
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

# Phase 3 curriculum + curiosity training
python training/train.py --curriculum --curiosity --maps-per-tier 20 --num-envs 8 --total-steps 200000
python training/train.py --dry-run --curriculum --curiosity --num-envs 4 --total-steps 4096 --stage-min-steps 512
```

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | baseline validator, notices, gitignore | done |
| 1 | `mapgen/`, `doomrl/obs.py`, `models.py`, `reward.py`, `vec.py`, `evaluate.py`, `train.py` | done |
| 2 | `doomrl/ppo.py`, `mapgen/batch.py`, ConvGRU/attention, `export.py` + `agent.py` | done (`export.py` needs `RecurrentState` update from Arun) |
| 3 | `doomrl/intrinsic.py`, `curriculum.py`, `MultiMapDoomEnv`, PPO/CLI wiring | done (training side); tier-4 gauntlet & ablations ongoing |
| 4 | final sweeps, frozen weights, `validate.py --docker`, brief | not started |

Design rationale and the integration decision (why MazeExplorer's ACS/`acc` path
is dropped) are in the workspace-level `devforge-mazeexplorer-plan.md`, outside
this repository.
