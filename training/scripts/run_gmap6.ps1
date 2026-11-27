$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$deadline = (Get-Date).AddMinutes(15)
while ((Get-Date) -lt $deadline) {
    $alive = (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'collect-gmap' } | Measure-Object).Count
    if ($alive -eq 0) { break }
    Start-Sleep -Seconds 10
}
Write-Output ("gmap6 collectors done {0}" -f (Get-Date -Format 'HH:mm:ss'))

& uv run python -m training.scripts.merge_gmap2 --tiers combat,exploration,progression,gauntlet --boost exploration=2 --prefix gmap6 --out gmap6_all *> training/reports/gmap6_merge.log
Get-Content training/reports/gmap6_merge.log -Tail 8

& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap6_all.npz --out training/runs/gmap6_all --base training/runs/gmap2_cep/policy.pt --gmap-thick --epochs 8 --lr 5e-4 --class-weight none --smooth 0.2 --smooth-epochs 2 --device cuda *> training/reports/gmap6_train.log
Get-Content training/reports/gmap6_train.log -Tail 5

$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,
           '--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7',
           '--variant','gmap6=agent:training/runs/gmap6_all','--device','cuda',
           '--report',"training/reports/gmap6_$tier.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/gmap6_$tier.eval.log" `
        -RedirectStandardError "training/reports/gmap6_$tier.eval.err"
}
$procs | Wait-Process
Write-Output 'gmap6 pipeline done'
Get-Date -Format 'HH:mm:ss'
