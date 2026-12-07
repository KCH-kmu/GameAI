param(
    [string]$RunId = ('MazeProtectedRecovery_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [int]$TotalSteps = 100000,
    [string]$InitializeFrom = '',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
if ($TotalSteps -lt 1) { throw 'TotalSteps must be positive.' }
if ($InitializeFrom) { throw 'Protected recovery loads the accepted baseline internally; omit InitializeFrom.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    $mazePython = Join-Path $PSScriptRoot '../ml-agents-4.1.0/.venv/Scripts/python.exe'
    $mazeConfig = Get-Content -LiteralPath 'config/MazeProtectedRecovery.yaml' -Raw
    $mazeConfig = [regex]::Replace($mazeConfig, 'max_steps: [0-9]+', "max_steps: $TotalSteps")
    $mazeConfigPath = Join-Path $PSScriptRoot 'Diagnostics/MazeRecoveryLaunch.yaml'
    [IO.File]::WriteAllText($mazeConfigPath, $mazeConfig)
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    Write-Host 'Joint direction/speed recovery; protected BC actor, PPO critic only; baseline noise unchanged.'
    Write-Host 'Open Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity, then Play when Listening appears.'
    $mazeArgs = @('TrainMazeProtectedRecovery.py', $mazeConfigPath, "--run-id=$RunId", '--seed=83', '--timeout-wait=300')
    if ($Resume) { $mazeArgs += '--resume' }
    elseif ($InitializeFrom) { $mazeArgs += "--initialize-from=$InitializeFrom" }
    & $mazePython @mazeArgs
    if ($LASTEXITCODE -ne 0) { throw "Trainer failed: $LASTEXITCODE" }
}
finally { Pop-Location }



