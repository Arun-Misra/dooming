$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

# 1. wait for the 16 collectors (their driver prints a marker when all are done)
$deadline = (Get-Date).AddMinutes(25)
while ((Get-Date) -lt $deadline) {
    $log = Get-Content 'training/reports/gmap2_all.log' -Raw -ErrorAction SilentlyContinue
    if ($log -match 'gmap2 collection done') { break }
    Start-Sleep -Seconds 10
}
Write-Output ("collectors finished at {0}" -f (Get-Date -Format 'HH:mm:ss'))

# 2. merge shards into per-tier + all-tier datasets
& uv run python training/scripts/merge_gmap2.py 2>&1 | Tee-Object -FilePath training/reports/gmap2_merge.log

# 3. train persistent-map policy: plain CE so the action marginal matches the
#    expert (no dithering), then a temporal smoothness fine-tune.
& uv run python -m training.scripts.expert_bc --train-gmap `
    --data training/data/gmap2_all.npz `
    --out training/runs/gmap2_all `
    --base training/runs/run_balanced_maps500/checkpoints/best.pt `
    --epochs 14 --lr 5e-4 --class-weight none --smooth 0.3 --smooth-epochs 4 --device cuda `
    2>&1 | Tee-Object -FilePath training/reports/gmap2_all.log

# 4. held-out suite, one process per tier
$evals = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @(
        'run', 'python', '-m', 'training.doomrl.evaluate',
        '--suite', 'generated',
        '--tiers', $tier,
        '--maps-per-tier', '4',
        '--seeds', '0',
        '--ticks', '2100',
        '--stochastic',
        '--temperature', '0.7',
        '--variant', "gmap2=agent:training/runs/gmap2_all",
        '--device', 'cuda',
        '--report', "training/reports/gmap2_$tier.md"
    )
    $evals += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/gmap2_$tier.log" `
        -RedirectStandardError "training/reports/gmap2_$tier.err"
}
$evals | Wait-Process
Write-Output 'gmap2 pipeline done'
Get-Date -Format 'HH:mm:ss'
