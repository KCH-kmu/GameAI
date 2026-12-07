param(
    [string]$RunId = 'MazeObstacle_01',
    [string]$Config = 'config/MazeObstacle.yaml',
    [string]$InitializeFrom = '',
    [switch]$Resume
)
# Standard ML-Agents training with obstacles ON.
# 1) Run this script.  2) When "Listening on port 5004" appears, open
#    Assets/AIG-Works/MazeProject/Scenes/MazeObstacleTraining.unity and press Play.
# Progress: ../ml-agents-4.1.0/.venv/Scripts/tensorboard.exe --logdir results
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:OMP_NUM_THREADS = '2'
    $learn = Join-Path $PSScriptRoot '../ml-agents-4.1.0/.venv/Scripts/mlagents-learn.exe'
    $learnArgs = @($Config, "--run-id=$RunId", '--timeout-wait=300')
    if ($Resume) { $learnArgs += '--resume' }
    elseif ($InitializeFrom) { $learnArgs += "--initialize-from=$InitializeFrom" }
    & $learn @learnArgs
    if ($LASTEXITCODE -ne 0) { throw "Trainer failed: $LASTEXITCODE" }
}
finally { Pop-Location }
