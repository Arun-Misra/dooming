$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$run = 'training/runs/gmap2_cep'
$tag = 'gmap2cep'
$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression') {
    $a = @('run','python','-m','training.doomrl.evaluate','--suite','generated','--tiers',$tier,
           '--maps-per-tier','4','--seeds','0','--ticks','2100','--stochastic','--temperature','0.7',
           '--variant', "$tag=agent:$run", '--device','cuda',
           '--report', "training/reports/${tag}_${tier}.md")
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/${tag}_${tier}.log" `
        -RedirectStandardError "training/reports/${tag}_${tier}.err"
}
$procs | Wait-Process
Write-Output 'cep eval done'
Get-Date -Format 'HH:mm:ss'
