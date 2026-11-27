$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap3b_all.npz --out training/runs/gmap3_all --base training/runs/gmap2_cep/policy.pt --epochs 120 --lr 3e-4 --class-weight none --smooth 0.3 --smooth-epochs 6 --save-every 100 --device cuda *> training/reports/gmap3b_train.log
Get-Content training/reports/gmap3b_train.log -Tail 5

$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,
           '--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7',
           '--variant','gmap3=agent:training/runs/gmap3_all','--device','cuda',
           '--report',"training/reports/gmap3_$tier.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/gmap3_$tier.eval.log" `
        -RedirectStandardError "training/reports/gmap3_$tier.eval.err"
}
$procs | Wait-Process
Write-Output 'gmap3b pipeline done'
Get-Date -Format 'HH:mm:ss'
