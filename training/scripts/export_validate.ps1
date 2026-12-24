$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$run = $args[0]
if (-not $run) { $run = 'training/runs/gmap2_all' }
$name = $args[1]
if (-not $name) { $name = 'gmap2_all' }

Copy-Item "$run/policy.pt" 'submission/weights/policy.pt' -Force
$h = (Get-FileHash 'submission/weights/policy.pt' -Algorithm SHA256).Hash
Write-Output "exported $run -> submission/weights/policy.pt sha256=$h"
& uv run python validate.py 2>&1 | Tee-Object -FilePath "training/reports/validate_$name.log" | Select-Object -Last 25
Get-Date -Format 'HH:mm:ss'
