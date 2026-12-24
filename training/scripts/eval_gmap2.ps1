$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$run = $args[0]
$tag = $args[1]
$tiers = $args[2]
$ticks = $args[3]
$maps = $args[4]
if (-not $run)  { $run = 'training/runs/gmap2_cep' }
if (-not $tag)  { $tag = 'gmap2cep' }
if (-not $tiers) { $tiers = 'combat,exploration,progression' }
if (-not $ticks) { $ticks = '2100' }
if (-not $maps)  { $maps = '4' }

$procs = @()
foreach ($tier in $tiers.Split(',')) {
    $a = @(
        'run', 'python', '-m', 'training.doomrl.evaluate',
        '--suite', 'generated', '--tiers', $tier,
        '--maps-per-tier', $maps, '--seeds', '0', '--ticks', $ticks,
        '--stochastic', '--temperature', '0.7',
        '--variant', "$tag=agent:$run",
        '--device', 'cuda',
        '--report', "training/reports/${tag}_${tier}_t$ticks" + "m$maps.md"
    )
    $procs += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/${tag}_${tier}_t$ticks" + "m$maps.log" `
        -RedirectStandardError "training/reports/${tag}_${tier}_t$ticks" + "m$maps.err"
}
$procs | Wait-Process
Write-Output "eval $tag done"
Get-Date -Format 'HH:mm:ss'
