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
| best / combat | 1 | 0% | 0% | -6.21 | -0.90 | 1.0 | 120 | 0.0 | 130 | 26 |
| best / exploration | 1 | 0% | 0% | -1.06 | 0.00 | 0.0 | 0 | 0.0 | 525 | 16 |
| best / progression | 1 | 0% | 0% | -0.91 | 0.00 | 0.0 | 0 | 0.0 | 525 | 13 |
| best / gauntlet | 1 | 0% | 0% | -1.02 | 0.00 | 0.0 | 0 | 0.0 | 525 | 3 |
| **best / all** | 4 | 0% | 0% | -2.30 | -0.23 | 0.2 | 30 | 0.0 | 426 | 14 |

> Metrics come from `privileged_state()` and are used for evaluation only.
> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.
