$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$deadline = (Get-Date).AddMinutes(25)
while ((Get-Date) -lt $deadline) {
    $alive = (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'collect-gmap' } | Measure-Object).Count
    if ($alive -eq 0) { break }
    Start-Sleep -Seconds 10
}
Write-Output ("gmap4 collectors done {0}" -f (Get-Date -Format 'HH:mm:ss'))

& uv run python -m training.scripts.merge_gmap2 --tiers combat,exploration,progression,gauntlet --boost exploration=2 --prefix gmap4 --out gmap4b_all *> training/reports/gmap4_merge.log
Get-Content training/reports/gmap4_merge.log -Tail 8

& uv run python -m training.scripts.expert_bc --train-gmap --data training/data/gmap4b_all.npz --out training/runs/gmap4_all --base training/runs/gmap2_cep/policy.pt --gmap-thick --epochs 60 --lr 3e-4 --class-weight none --smooth 0.3 --smooth-epochs 5 --save-every 50 --device cuda *> training/reports/gmap4_train.log
Get-Content training/reports/gmap4_train.log -Tail 5

$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,
           '--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7',
           '--variant','gmap4=agent:training/runs/gmap4_all','--device','cuda',
           '--report',"training/reports/gmap4_$tier.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/gmap4_$tier.eval.log" `
        -RedirectStandardError "training/reports/gmap4_$tier.eval.err"
}
$procs | Wait-Process
Write-Output 'gmap4 pipeline done'
Get-Date -Format 'HH:mm:ss'
