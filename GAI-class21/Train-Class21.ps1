param(
    [string]$RunId = ('WallJump_Class21_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $pythonExe = Join-Path $PSScriptRoot '..\ml-agents-4.1.0\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) {
        throw 'The existing ML-Agents Python environment was not found next to this project.'
    }
    Write-Host 'Open Assets/Scenes/Class21WallJumpTraining.unity in Unity.'
    Write-Host 'Press Play after the trainer displays Listening on port 5004.'
    Write-Host "Run: $RunId | 300000 steps for each behavior | PPO"
    $trainerArgs = @('-m', 'mlagents.trainers.learn', 'config/WallJump.yaml', "--run-id=$RunId", '--timeout-wait=300')
    if ($Resume) { $trainerArgs += '--resume' }
    & $pythonExe @trainerArgs
    if ($LASTEXITCODE -ne 0) { throw "ML-Agents exited with code $LASTEXITCODE" }
}
finally { Pop-Location }
