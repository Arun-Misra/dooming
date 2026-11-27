$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

# wait for the merge (started separately) to finish
$deadline = (Get-Date).AddMinutes(12)
while ((Get-Date) -lt $deadline) {
    if (Test-Path 'training/data/gmap2_cep.npz') { break }
    Start-Sleep -Seconds 5
}
if (-not (Test-Path 'training/data/gmap2_cep.npz')) { Write-Output 'merge missing'; exit 1 }

& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap2_cep.npz --out training/runs/gmap2_cep --base training/runs/run_balanced_maps500/checkpoints/best.pt --epochs 12 --lr 5e-4 --class-weight none --smooth 0.3 --smooth-epochs 4 --device cuda *> training/reports/gmap2_cep_train.log

$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,'--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7','--variant','gmap2cep=agent:training/runs/gmap2_cep','--device','cuda','--report',"training/reports/gmap2cep_$tier.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "training/reports/gmap2cep_$tier.log" -RedirectStandardError "training/reports/gmap2cep_$tier.err"
}
$procs | Wait-Process
Write-Output 'cep pipeline done'
Get-Date -Format 'HH:mm:ss'
