# Launch concurrent training runs plus one live viewer.
#
#   .\training\scripts\parallel_train.ps1 -Minutes 30 -Envs 7
#
# Three presets train concurrently (all headless, as the engine always is during
# training); the browser viewer follows run_balanced/latest.pt and reloads the policy
# whenever a new checkpoint lands. Everything is killed after -Minutes.
# Keep -TotalSteps close to what fits in -Minutes: curriculum caps and the LR
# anneal are fractions of it, and a huge value keeps the agent in warmup forever.
# Measured on this laptop: ~32 steps/s for 7 envs (~4.6 steps/s/env), so 30 min
# x 7 envs is ~60k steps. One 20-env run gets ~165k steps for a single policy.
#
# Requirements: `uv sync --group train` first (venv + CUDA torch).

param(
    [int]$Minutes = 30,
    [int]$Envs = 7,
    [int]$MapsPerTier = 10,
    [int]$TotalSteps = 60000,
    [int]$Port = 8765,
    [string]$OutRoot = "training\runs"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run: uv sync --group train" }
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

$runs = @(
    @{ name = "run_balanced"; seed = 0; preset = "balanced" },
    @{ name = "run_explore";  seed = 1; preset = "high_explore" },
    @{ name = "run_combat";   seed = 2; preset = "combat_focus" }
)

$procs = @()
foreach ($r in $runs) {
    $logOut = Join-Path $OutRoot ("{0}.out" -f $r.name)
    $logErr = Join-Path $OutRoot ("{0}.err" -f $r.name)
    $args = @(
        "-m", "training.train",
        "--device", "cuda",
        "--curriculum", "--curiosity",
        "--num-envs", $Envs,
        "--preset", $r.preset,
        "--seed", $r.seed,
        "--maps-per-tier", $MapsPerTier,
        "--total-steps", $TotalSteps,
        "--save-interval", "5",
        "--run-name", $r.name
    )
    $p = Start-Process -FilePath $py -ArgumentList $args -PassThru `
        -RedirectStandardOutput $logOut -RedirectStandardError $logErr
    $procs += $p
    Write-Host ("started {0,-14} pid={1,-6} preset={2}" -f $r.name, $p.Id, $r.preset)
}

# Wait for the first checkpoint, then attach the live viewer to that run.
$watchCkpt = Join-Path $OutRoot "run_balanced\checkpoints\latest.pt"
$deadline = (Get-Date).AddMinutes(5)
while (-not (Test-Path $watchCkpt) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5 }

if (Test-Path $watchCkpt) {
    $watchMap = Get-ChildItem (Join-Path (Get-Location) "training\maps\run_balanced_curriculum\gauntlet") `
        -Filter "*.wad" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    $watchArgs = @(
        "-m", "training.doomrl.watch",
        "--weights", $watchCkpt,
        "--reload", "5",
        "--episodes", "0",
        "--speed", "1",
        "--stochastic",
        "--port", $Port
    )
    if ($watchMap) { $watchArgs += @("--map", $watchMap) }
    $watch = Start-Process -FilePath $py -ArgumentList $watchArgs `
       -PassThru -RedirectStandardOutput (Join-Path $OutRoot "watch.out") `
       -RedirectStandardError (Join-Path $OutRoot "watch.err")
    Write-Host ("live viewer  http://localhost:{0}  pid={1}  (follows run_balanced/latest.pt)" -f $Port, $watch.Id)
} else {
    $watch = $null
    Write-Host "WARN: latest.pt not found after 5 minutes; viewer not started"
}

Write-Host ("training for {0} minutes..." -f $Minutes)
Start-Sleep -Seconds ($Minutes * 60)

foreach ($p in $procs) {
    if (-not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null }
}
if ($watch -and -not $watch.HasExited) { taskkill /PID $watch.Id /T /F | Out-Null }

Write-Host ""
Write-Host "stopped. checkpoints:"
foreach ($r in $runs) {
    $ck = Join-Path $OutRoot ("{0}\checkpoints\best.pt" -f $r.name)
    $latest = Join-Path $OutRoot ("{0}\checkpoints\latest.pt" -f $r.name)
    $shown = if (Test-Path $ck) { $ck } elseif (Test-Path $latest) { $latest } else { "(none)" }
    Write-Host ("  {0,-14} {1}" -f $r.name, $shown)
}
Write-Host ""
Write-Host "export the winner:  uv run python -m training.export --checkpoint <path>"
