$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-ChildItem -LiteralPath 'Assets/Demonstrations' -Filter '*.demo')) {
    throw 'Record PushBall demonstrations before starting GAIL training.'
}
& '../ml-agents-4.1.0/.venv/Scripts/mlagents-learn.exe' 'config/pushball_gail.yaml' --run-id=PushBall_GAIL_Class20_01 --timeout-wait=300
