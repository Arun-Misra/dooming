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
| best / combat | 1 | 0% | 0% | 7.11 | 0.40 | 4.0 | 126 | 0.0 | 525 | 42 |
| best / exploration | 1 | 0% | 0% | 1.23 | 0.00 | 0.0 | 0 | 0.0 | 525 | 7 |
| best / progression | 1 | 0% | 0% | 1.47 | 0.00 | 0.0 | 0 | 0.0 | 525 | 16 |
| best / gauntlet | 1 | 0% | 0% | 5.62 | 0.20 | 2.0 | 39 | 0.0 | 525 | 68 |
| **best / all** | 4 | 0% | 0% | 3.86 | 0.15 | 1.5 | 41 | 0.0 | 525 | 33 |

> Metrics come from `privileged_state()` and are used for evaluation only.
> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.
