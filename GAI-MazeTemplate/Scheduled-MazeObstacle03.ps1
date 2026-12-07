# Unattended run 03 (no Claude tokens): train -> Play via editor bridge -> copy model -> 1x obstacle evaluation -> summary.
# Requires: Unity editor open on this project (any saved scene), nothing else using port 5004.
param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root
$dir = Join-Path $root 'Diagnostics/ObstacleTraining'
$log = Join-Path $dir 'scheduled-03.log'
function Write-Step([string]$m) { $line = (Get-Date -Format 'HH:mm:ss') + ' ' + $m; Add-Content -LiteralPath $log -Value $line -Encoding utf8; Write-Host $line }
$bridge = Join-Path $root 'Diagnostics/FourStagePPO/batch'
function Send-Bridge([hashtable]$req, [int]$timeoutSec = 120) {
    $req.id = 'sched03-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
    ($req | ConvertTo-Json -Compress) | Set-Content -LiteralPath (Join-Path $bridge 'request.json') -Encoding utf8
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 2
        try { $ack = Get-Content -LiteralPath (Join-Path $bridge 'ack.json') -Raw | ConvertFrom-Json } catch { continue }
        if ($ack.id -eq $req.id) { if (-not $ack.ok) { throw "Bridge $($req.op) failed: $($ack.error)" }; return $ack.result }
    }
    throw "Bridge $($req.op) timed out (is the Unity editor open?)"
}
try {
    Write-Step 'start run 03'
    if (Get-NetTCPConnection -LocalPort 5004 -State Listen -ErrorAction SilentlyContinue) { throw 'port 5004 already in use' }
    if (Test-Path (Join-Path $root 'results/MazeObstacle_03')) { throw 'results/MazeObstacle_03 already exists' }
    if (-not (Test-Path (Join-Path $root 'results/MazeObstacle_02/MazeObstacle/checkpoint.pt'))) { throw 'missing MazeObstacle_02 checkpoint' }
    if ($DryRun) { Write-Step 'dry run: checks passed'; Write-Step ('bridge ping: ' + (Send-Bridge @{ op = 'stop' } 30)); return }

    $learn = Join-Path $root '../ml-agents-4.1.0/.venv/Scripts/mlagents-learn.exe'
    $out = Join-Path $dir 'MazeObstacle_03.out.log'; $err = Join-Path $dir 'MazeObstacle_03.log'
    $env:OMP_NUM_THREADS = '2'
    $trainer = Start-Process -FilePath $learn -WorkingDirectory $root -PassThru -WindowStyle Minimized `
        -ArgumentList @('config/MazeObstacle_03.yaml', '--run-id=MazeObstacle_03', '--initialize-from=MazeObstacle_02', '--timeout-wait=300') `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Write-Step "trainer pid $($trainer.Id)"
    $deadline = (Get-Date).AddMinutes(3)
    while (-not ((Get-Content $err, $out -Raw -ErrorAction SilentlyContinue) -match 'Listening on port')) {
        if ($trainer.HasExited -or (Get-Date) -gt $deadline) { throw 'trainer did not start listening' }
        Start-Sleep 2
    }
    Write-Step ('play: ' + (Send-Bridge @{ op = 'play_obstacle_training' }))
    $trainer.WaitForExit(120 * 60 * 1000) | Out-Null
    if (-not $trainer.HasExited) { throw 'training exceeded 120 minutes' }
    Write-Step "trainer exited $($trainer.ExitCode)"
    $onnx = Join-Path $root 'results/MazeObstacle_03/MazeObstacle.onnx'
    if (-not (Test-Path $onnx)) { throw 'no exported model' }
    & (Join-Path $root '../ml-agents-4.1.0/.venv/Scripts/python.exe') Diagnostics/ObstacleTraining/report.py MazeObstacle_03 |
        Set-Content (Join-Path $dir 'report-03.txt') -Encoding utf8
    Start-Sleep 10
    Write-Step ('stop: ' + (Send-Bridge @{ op = 'stop' } 60))
    Copy-Item $onnx (Join-Path $root 'Assets/AIG-Works/MazeProject/Models/MazeObstacle_03.onnx')
    Write-Step ('evaluate: ' + (Send-Bridge @{ op = 'evaluate_plan'; plan = 'obstacle-eval-mazeobstacle03-x1.json' } 180))
    $status = Join-Path $root 'Diagnostics/TeacherCollection/obstacle-eval-mazeobstacle03-x1.json.status.json'
    $deadline = (Get-Date).AddMinutes(20)
    while (-not (Test-Path $status)) { if ((Get-Date) -gt $deadline) { throw 'evaluation timed out' }; Start-Sleep 5 }
    Write-Step ('evaluation ' + (Get-Content $status -Raw | ConvertFrom-Json).status)
    $rows = Get-ChildItem (Join-Path $root 'Diagnostics/TeacherCollection/obstacles/mazeobstacle-03-x1/*.json') | ForEach-Object {
        $d = Get-Content $_ -Raw | ConvertFrom-Json; [pscustomobject]@{ spawn = $d.spawn; outcome = $d.outcome; sec = [math]::Round($d.seconds, 1) } }
    $lines = @("MazeObstacle_03 1x obstacle evaluation: total $($rows.Count)")
    $lines += $rows | Group-Object outcome | ForEach-Object { "$($_.Name): $($_.Count)" }
    $lines += $rows | Group-Object spawn | Sort-Object { [int]$_.Name } | ForEach-Object {
        $ok = @($_.Group | Where-Object outcome -eq 'Goal'); "S$($_.Name): goal $($ok.Count)/8 " + (($_.Group | ForEach-Object { "$($_.outcome.Substring(0,1))$($_.sec)" }) -join ' ') }
    $lines | Set-Content (Join-Path $dir 'result-03-x1.txt') -Encoding utf8
    Write-Step 'done'
}
catch { Write-Step ('FAILED: ' + $_.Exception.Message); exit 1 }
