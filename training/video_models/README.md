# Video model checkpoint (RGB3-combat)

This is the exact policy used for the held-out scenario recordings:

- `training/video_models/rgb3_combat_scenario.pt`
- SHA-256: `B8CD533A7CA4653E2140B5882A51222AB89AD0A791AD2E107DF34BBE74176D06`
- Identical to `submission/weights/policy.pt` and `training/runs/rgb3_combat/policy.pt`
- Architecture: base rays/entities/ConvGRU + RGB branch (`use_rgb=true`)
- Inference: stochastic temperature 0.7
- Held-out Tier 1: 25% exits, 44 cells, 4.2 kills, 0 damage
- Videos recorded with this checkpoint:
  - `training/reports/scenario_combat.mp4` (exit at 507)
  - `training/reports/scenario_exploration.mp4` (tick cap 525)
  - `training/reports/scenario_progression.mp4` (tick cap 525)
  - `training/reports/scenario_gauntlet.mp4` (tick cap 525)
- Contact sheets: `training/reports/scenario_<tier>_contact.png`
