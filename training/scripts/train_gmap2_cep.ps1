$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

& uv run python training/scripts/merge_gmap2.py --tiers combat,exploration,progression --out gmap2_cep `
    2>&1 | Tee-Object -FilePath training/reports/gmap2_cep_merge.log

& uv run python -m training.scripts.expert_bc --train-gmap `
    --data training/data/gmap2_cep.npz `
    --out training/runs/gmap2_cep `
    --base training/runs/run_balanced_maps500/checkpoints/best.pt `
    --epochs 12 --lr 5e-4 --class-weight none --smooth 0.3 --smooth-epochs 4 --device cuda `
    2>&1 | Tee-Object -FilePath training/reports/gmap2_cep_train.log

Write-Output 'gmap2_cep trained'
Get-Date -Format 'HH:mm:ss'
