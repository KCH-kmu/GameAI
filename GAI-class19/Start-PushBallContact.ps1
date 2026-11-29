param([switch]$Resume)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$trainer = Join-Path $PSScriptRoot '..\ml-agents-4.1.0\.venv\Scripts\mlagents-learn.exe'
$runId = 'PushBall_contact01'
if ($Resume) {
    & $trainer '.\config\pushball_contact.yaml' "--run-id=$runId" --resume --timeout-wait=300
} else {
    if (Test-Path -LiteralPath (Join-Path 'results' $runId)) {
        throw 'Run already exists. Use .\Start-PushBallContact.ps1 -Resume to continue.'
    }
    & $trainer '.\config\pushball_contact.yaml' "--run-id=$runId" --initialize-from=PushBall_behind01 --timeout-wait=300
}
