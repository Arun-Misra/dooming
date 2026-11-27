$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

$weights = $args[0]
if (-not $weights) { $weights = 'training/runs/gmap2_all/policy.pt' }
$tag = $args[1]
if (-not $tag) { $tag = 'gmap2' }

foreach ($m in 'combat_0', 'exploration_0', 'progression_0', 'gauntlet_0') {
    $mp4 = "training/reports/gmapview_${tag}_$m.mp4"
    & uv run python -m training.scripts.record_gmap `
        --map "training/maps/heldout_check/$m.wad" `
        --weights $weights `
        --out $mp4 --ticks 2100 --fps 10 --temperature 0.7
    if (Test-Path $mp4) {
        & ffmpeg -y -loglevel error -i $mp4 `
            -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)+eq(n\,180)+eq(n\,240)+eq(n\,300)',scale=420:180,tile=3x2" `
            -frames:v 1 "training/reports/gmapview_${tag}_${m}_contact.png"
        $info = & ffprobe -v error -select_streams v:0 -count_frames `
            -show_entries stream=nb_read_frames,width,height,codec_name -of csv=p=0 $mp4
        Write-Output ("{0} {1}" -f $mp4, $info)
    }
}
Write-Output 'gmap previews done'
Get-Date -Format 'HH:mm:ss'
