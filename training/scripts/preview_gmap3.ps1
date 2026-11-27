$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$deadline = (Get-Date).AddMinutes(20)
$w = 'training/runs/gmap3_all/policy.pt'
while ((Get-Date) -lt $deadline) {
    if (Test-Path 'training/runs/gmap3_all/epoch100.pt') { $w = 'training/runs/gmap3_all/epoch100.pt'; break }
    if (Test-Path $w) { break }
    Start-Sleep -Seconds 10
}
Write-Output "weights=$w"
Get-Date -Format 'HH:mm:ss'

foreach ($m in 'exploration_0', 'combat_0') {
    $mp4 = "training/reports/gmapview3_$m.mp4"
    & uv run python -m training.scripts.record_gmap --map "training/maps/heldout_check/$m.wad" --weights $w --out $mp4 --ticks 2100 --fps 10 --temperature 0.7 *> "training/reports/gmapview3_$m.log"
    Get-Content "training/reports/gmapview3_$m.log" -Tail 2
    if (Test-Path $mp4) {
        & ffmpeg -y -loglevel error -i $mp4 -vf "select='eq(n\,0)+eq(n\,80)+eq(n\,160)+eq(n\,240)+eq(n\,320)+eq(n\,420)',scale=420:180,tile=3x2" -frames:v 1 "training/reports/gmapview3_${m}_contact.png"
    }
}
Write-Output 'previews done'
Get-Date -Format 'HH:mm:ss'
