# Phase 3 — per-tier evaluation

- suite: `generated`
- tiers: combat, exploration, progression, gauntlet
- maps per tier: 1
- seeds: 0
- variants: `random`, `init`
- ticks per episode: 2100

| Variant | Tier | Episodes | Exit | Return | Kills | Damage | Keys | Steps | Cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random / combat | 1 | 0% | -1.00 | 0.0 | 105 | 0.0 | 130 | 16 |
| random / exploration | 1 | 0% | -0.90 | 1.0 | 117 | 0.0 | 458 | 38 |
| random / progression | 1 | 0% | 0.00 | 0.0 | 0 | 0.0 | 525 | 20 |
| random / gauntlet | 1 | 0% | -1.00 | 0.0 | 102 | 0.0 | 140 | 16 |
| **random / all** | 4 | 0% | -0.72 | 0.2 | 81 | 0.0 | 313 | 22 |
| init / combat | 1 | 0% | -1.00 | 0.0 | 105 | 0.0 | 184 | 16 |
| init / exploration | 1 | 0% | -0.90 | 1.0 | 105 | 0.0 | 371 | 16 |
| init / progression | 1 | 0% | -1.00 | 0.0 | 105 | 0.0 | 164 | 14 |
| init / gauntlet | 1 | 0% | -1.00 | 0.0 | 111 | 0.0 | 168 | 25 |
| **init / all** | 4 | 0% | -0.97 | 0.2 | 106 | 0.0 | 222 | 18 |

> Metrics come from `privileged_state()` and are used for evaluation only.
> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.
