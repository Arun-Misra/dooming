$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$fx = 'C:\Users\kanha\Downloads\devforge-doom-template-main\tests\fixtures'
$w = 'training/runs/rgb3_all/policy.pt'
New-Item -ItemType Directory -Force -Path 'training/reports/fixtures' | Out-Null

foreach ($f in Get-ChildItem $fx -Filter *.wad) {
    $tag = [System.IO.Path]::GetFileNameWithoutExtension($f.Name)
    $mp4 = "training/reports/fixtures/$tag.mp4"
    & uv run python -m training.scripts.record_run --mode policy --weights $w --map $f.FullName --out $mp4 --ticks 2100 --fps 10 --temperature 0.7 *> "training/reports/fixtures/$tag.log"
    $line = Get-Content "training/reports/fixtures/$tag.log" -Tail 1 -ErrorAction SilentlyContinue
    Write-Output "$tag -> $line"
    if (Test-Path $mp4) {
        & ffmpeg -y -loglevel error -i $mp4 -vf "select='eq(n\,0)+eq(n\,70)+eq(n\,140)+eq(n\,210)+eq(n\,280)+eq(n\,350)',scale=480:360,tile=3x2" -frames:v 1 "training/reports/fixtures/${tag}_contact.png"
    }
}
Write-Output 'fixture mp4s done'
Get-Date -Format 'HH:mm:ss'
