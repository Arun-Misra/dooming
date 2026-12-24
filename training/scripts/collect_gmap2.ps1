$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$uv = 'C:\Users\kanha\AppData\Local\Programs\Python\Python310\Scripts\uv.exe'
$procs = @()
foreach ($tier in 'combat', 'exploration', 'progression', 'gauntlet') {
    for ($i = 0; $i -lt 4; $i++) {
        $start = $i * 25
        $out = "training/data/gmap2_${tier}_$i.npz"
        $a = @(
            'run', 'python', '-m', 'training.scripts.expert_bc',
            '--collect-gmap',
            '--maps', "training/maps/big2000/$tier",
            '--start-index', "$start",
            '--max-maps', '25',
            '--data', $out,
            '--base', 'training/runs/run_balanced_maps500/checkpoints/best.pt',
            '--ticks', '2100',
            '--device', 'cpu'
        )
        $procs += Start-Process -FilePath $uv -ArgumentList $a -NoNewWindow -PassThru `
            -RedirectStandardOutput "training/reports/gmap2_${tier}_$i.log" `
            -RedirectStandardError "training/reports/gmap2_${tier}_$i.err"
    }
}
"started $($procs.Count) gmap2 collectors"
$procs | Wait-Process
'gmap2 collection done'
Get-ChildItem training/data -Filter 'gmap2_*.npz' | Measure-Object -Property Length -Sum | Select-Object Count, Sum
