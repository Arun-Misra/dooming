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
| best / combat | 1 | 0% | 0% | -7.92 | -1.00 | 0.0 | 120 | 0.0 | 64 | 14 |
| best / exploration | 1 | 0% | 0% | 5.92 | 0.30 | 3.0 | 99 | 0.0 | 525 | 48 |
| best / progression | 1 | 0% | 0% | 2.20 | 0.00 | 0.0 | 0 | 0.0 | 525 | 66 |
| best / gauntlet | 1 | 0% | 0% | 2.39 | 0.10 | 1.0 | 36 | 0.0 | 525 | 17 |
| **best / all** | 4 | 0% | 0% | 0.65 | -0.15 | 1.0 | 64 | 0.0 | 410 | 36 |

> Metrics come from `privileged_state()` and are used for evaluation only.
> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.
