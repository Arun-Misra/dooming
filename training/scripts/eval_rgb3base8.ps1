$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$evals = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    $a = @(
        'run', 'python', '-m', 'training.doomrl.evaluate',
        '--suite', 'generated', '--tiers', $tier,
        '--maps-per-tier', '8', '--seeds', '0', '--ticks', '2100',
        '--stochastic', '--temperature', '0.7',
        '--variant', 'rgb3base=agent:training/runs/rgb3_combat',
        '--device', 'cuda',
        '--report', "training/reports/rgb3base8_$tier.md"
    )
    $evals += Start-Process -FilePath 'uv' -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardOutput "training/reports/rgb3base8_$tier.log" `
        -RedirectStandardError "training/reports/rgb3base8_$tier.err"
}
$evals | Wait-Process
'rgb3 8-map baseline done'
Get-Date -Format 'HH:mm:ss'
