# Phase 3 — per-tier evaluation

- suite: `generated`
- tiers: combat, exploration, progression, gauntlet
- maps per tier: 1
- seeds: 0
- variants: `best`
- device: `cuda`
- ticks per episode: 2100

| Variant | Tier | Episodes | Exit | Exit share | Shaped | Raw | Kills | Damage | Keys | Steps | Cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best / combat | 1 | 0% | 0% | -6.30 | -0.90 | 1.0 | 129 | 0.0 | 142 | 19 |
| best / exploration | 1 | 0% | 0% | 0.22 | 0.00 | 0.0 | 0 | 0.0 | 525 | 33 |
| best / progression | 1 | 0% | 0% | -6.84 | -1.00 | 0.0 | 108 | 0.0 | 232 | 28 |
| best / gauntlet | 1 | 0% | 0% | 1.30 | 0.10 | 1.0 | 57 | 0.0 | 525 | 58 |
| **best / all** | 4 | 0% | 0% | -2.90 | -0.45 | 0.5 | 74 | 0.0 | 356 | 34 |

> Metrics come from `privileged_state()` and are used for evaluation only.
> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.
