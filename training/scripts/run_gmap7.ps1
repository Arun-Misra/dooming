$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$deadline = (Get-Date).AddMinutes(15)
while ((Get-Date) -lt $deadline) {
    $alive = (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'collect-gmap' } | Measure-Object).Count
    if ($alive -eq 0) { break }
    Start-Sleep -Seconds 10
}
Write-Output ("gmap7 collectors done {0}" -f (Get-Date -Format 'HH:mm:ss'))

& uv run python -m training.scripts.merge_gmap2 --tiers combat,exploration,progression,gauntlet --boost exploration=2 --prefix gmap7 --out gmap7_all *> training/reports/gmap7_merge.log
Get-Content training/reports/gmap7_merge.log -Tail 6

& uv run python -m training.scripts.mix_npz --inputs training/data/gmap6_all.npz,training/data/gmap7_all.npz --out gmap7mix *> training/reports/gmap7_mix.log
Get-Content training/reports/gmap7_mix.log -Tail 3

& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap7mix.npz --out training/runs/gmap7_all --base training/runs/gmap6_all/policy.pt --gmap-thick --epochs 8 --lr 3e-4 --class-weight none --smooth 0.2 --smooth-epochs 2 --device cuda *> training/reports/gmap7_train.log
Get-Content training/reports/gmap7_train.log -Tail 4

$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,
           '--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7',
           '--variant','gmap7=agent:training/runs/gmap7_all','--device','cuda',
           '--report',"training/reports/gmap7_$tier.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/gmap7_$tier.eval.log" `
        -RedirectStandardError "training/reports/gmap7_$tier.eval.err"
}
$procs | Wait-Process
Write-Output 'gmap7 pipeline done'
Get-Date -Format 'HH:mm:ss'
