$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

# wait for every gmap3 collector to exit (avoids reading a half-written npz)
$deadline = (Get-Date).AddMinutes(20)
while ((Get-Date) -lt $deadline) {
    $alive = (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'collect-gmap' } | Measure-Object).Count
    if ($alive -eq 0) { break }
    Start-Sleep -Seconds 10
}
Write-Output ("collectors done {0}" -f (Get-Date -Format 'HH:mm:ss'))

& uv run python -m training.scripts.merge_gmap2 --tiers combat,exploration,progression,gauntlet --boost exploration=2 --out gmap3_all *> training/reports/gmap3_merge.log
Get-Content training/reports/gmap3_merge.log -Tail 8

# resume from the latest trained map policy (same map encoder, same frozen trunk)
& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap3_all.npz --out training/runs/gmap3_all --base training/runs/gmap2_cep/policy.pt --epochs 120 --lr 3e-4 --class-weight none --smooth 0.3 --smooth-epochs 6 --save-every 100 --device cuda *> training/reports/gmap3_all_train.log
Get-Content training/reports/gmap3_all_train.log -Tail 6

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
Write-Output 'gmap3 pipeline done'
Get-Date -Format 'HH:mm:ss'
