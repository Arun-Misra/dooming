# CONTEXT.md — project knowledge

Everything a teammate (or an AI agent) needs before touching code.
Rules of collaboration live in `AGENTS.md`; the full design plan lives outside
this repo at `../devforge-mazeexplorer-plan.md`.

---

## 1. What we are building

An agent for **Yugaantar 2026 · DevForge — Track 1: "Can It Play DOOM?"**
(see `../Yugaantar DevForge Tracks.md` for the verbatim brief).

Train a neural network, purely by interaction with ViZDoom, that plays **unseen**
DOOM maps zero-shot: survive combat, explore multi-room layouts, find keycards,
unlock locked doors, reach the exit. No dataset. No hardcoded scripts.

Scoring is non-binary across four hidden-map tiers:
1. Combat & survival
2. Multi-room exploration
3. Long-horizon progression (key -> locked door -> exit)
4. Full gauntlet

Points: exit (largest) > progression > exploration > combat, minus damage/death
penalties. Harder tiers weigh more.

---

## 2. Repository facts

- Built from the official `devforge-doom-template` (contract `1.0.0-draft`).
- `env/` = official wrapper. **Frozen.** It produces the observation dict and
  computes rays / doors / locked doors / key flags in Python.
- `submission/` = what the scorer runs. `submission/agent.py` defines `DoomAgent`
  with `__init__(observation_space, action_space, device)`, `reset()`,
  `act(observation) -> np.ndarray(9,)`.
- `validate.py` = local scorer emulation. Run it before every PR.
- `training/` = our pipeline. Never imported by `submission/`.

### Observation (frozen)
`rgb` 120x160x3 · `depth` 120x160 · `vitals` (17) · `rays` (64 distances +
6-way hit type) · `visible_entities` (32 slots: features, type, mask).
All ego-centric; no absolute coordinates.

### Action (frozen)
`MultiBinary(9)`: forward, backward, strafe L, strafe R, turn L, turn R, attack,
use, next weapon. `USE` and `SELECT_NEXT_WEAPON` fire on the button-down edge.

### Limits
4 ticks per decision; 2,100-4,200 ticks per map; 40 ms per decision average;
60 s init, 5 s per `act` (10 s for the first); 1 CPU thread; 8 GB RAM; 2 GB VRAM;
repo <= 1 GB with LFS. Values in `env/doom_env/limits.py`.

---

## 3. Integration decision: what we take from where

| Source | Take | Reject |
| --- | --- | --- |
| `devforge-doom-template` | everything: contract, wrapper, validator | — |
| `MazeExplorer-master` (MIT) | `maze.py` topology generator; methodology (unique maps, random spawn/textures/keys, train/test split, baseline protocol) | its `gym` 0.21 wrapper, ACS template, `acc` submodule, walls-only WAD writer, 42x42 RGB policy |
| `Deep-RL-applied-to-DOOM` | ideas only: recurrent actor-critic, curiosity | TF1 / Python 3.6 stack |
| `Reinforcement_Learning_Doom` | baseline ideas only | wholesale reuse (already > 1 GB, SB3 defaults) |

Why the ACS path is dropped: `sensors.py` already derives keys/doors/locked doors
from engine state, and the `rheit/acc` submodule is empty and needs a C build.
Training maps are therefore **plain vanilla Doom maps, no ACS, no engine mods**.

Attribution: `THIRD_PARTY_NOTICES.md`; ported files keep the Microsoft header.

---

## 4. Target architecture (agreed design)

```
rays(64+6)      -> Conv1d encoder ------------------ 128
ray splat       -> ego occupancy grid 31x31 ---------+
                   + ConvGRU spatial memory (24ch) -- 96
visible_entities -> per-entity MLP + masked attention 96   (variable enemy count)
vitals(17)      -> MLP ------------------------------ 64
depth (opt.)    -> small CNN ------------------------ 64
                     concat -> Linear 256 -> GRU(256)
                     -> 22 macro-actions (mapped to the 9-bit contract vector)
                     -> value head
                     -> auxiliary: forward model, inverse action, RND
```

Macro-actions (never contradictory buttons) are how we map a categorical policy
onto `MultiBinary(9)`. The ego-grid is a learned latent, not a pathfinder.

Reward shaping (training only, from `privileged_state()`): exit, death, keys,
kills, damage, newly opened doors, new world cells, time penalty, plus a
normalised curiosity bonus. At inference the agent only sees the observation dict.

Training: custom recurrent PPO (no Stable-Baselines3), 8 subprocess envs,
curriculum `warmup -> combat -> exploration -> progression -> gauntlet` with
replay mixing to avoid forgetting.

---

## 5. Phase plan and per-person deliverables

Each person reports every phase in `notes/<name>.md` (see `AGENTS.md` §3).

| Phase | Yash (training) | Om (maps, macOS) | Krish (perception/model) | Arun (eval/submission) |
| --- | --- | --- | --- | --- |
| 1 | reward shaping, subprocess vec envs, `train.py` CLI | maze port, tier layouts, vanilla multi-sector WAD writer, spike test | `obs.py` tensoriser, model forward pass, unit tests on fake obs | eval harness on `two_rooms`, random-baseline metrics table |
| 2 | recurrent PPO + GAE + checkpoints, 50k-step smoke run | 500-map batch generation, domain randomisation, held-out seed suite | ego-grid ConvGRU, entity attention, latency budget check | wire trained weights into `submission/agent.py`, `validate.py` green |
| 3 | curriculum ladder + replay mixing, tuning | tier-4 gauntlet generator, generation perf, map-suite freeze | RND/curiosity, normalisation stats exported with weights | per-tier metrics, ablation runs, per-tier report |
| 4 | final training sweeps, hyperparameters | final map suite, regeneration docs | model freeze + export parity with `submission/model.py` | release `dev -> master`, LFS weights, `validate.py --docker`, 2-page brief |

---

## 6. Environment

- Python **3.13** via `uv` (`uv sync`), `vizdoom==1.3.3`, `gymnasium>=1.0`,
  `numpy>=2.0`. Base image also ships `torch`, `jax`, `scipy`, `opencv-headless`.
- Local machine (Arun): Windows, CPU-only validation works.
- Trainer: add `torch` etc. to the `train` dependency group, not to
  `submission/requirements.txt`.
- Validation on Windows needs `PYTHONIOENCODING=utf-8` (the validator prints
  Unicode glyphs; pre-existing template issue, do not patch `validate.py`).

---

## 7. Known gotchas

- **macOS (Om):** `vizdoom` 1.3.3 has no Intel-Mac wheel; Apple Silicon + macOS 15+
  is fine. If `import vizdoom` fails, mapgen work must still run: gate env tests
  with `pytest.importorskip("vizdoom")` and test WAD structure directly.
- **No `os.fork`** anywhere in `training/` (breaks on macOS/Windows). Use
  `subprocess`/`spawn`, `pathlib` paths, no `/proc`, no `sched_setaffinity`,
  no `resource` module, no shell-language assumptions.
- **No unconditional CUDA:** always `device = "cuda" if available else "cpu"`.
- ViZDoom reports at most **2,048 sectors**; keep generated maps under ~200.
- Generated WADs have no NODES/BLOCKMAP lumps. Chocolate-Doom-derived ViZDoom has
  historically rebuilt them; **the phase-1 spike must confirm this** before the
  generator is relied on. Fallback: emit BLOCKMAP, or build nodes offline.
- Door semantics: `USE` presses on the button-down edge, and pressing again on a
  moving door reverses it. The agent needs an explicit USE release step.
- Map generation is training-only; evaluation uses the vanilla engine.
- `submission/` untracked, ignored, or uncommitted files make `validate.py` fail
  or warn. Commit weights (via LFS) before validating the final commit.
- Do not commit weights outside LFS; the 1 GB cap includes LFS objects.
