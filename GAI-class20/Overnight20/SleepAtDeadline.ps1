param([string]$Root)
$ErrorActionPreference='Stop'
$deadline=[DateTimeOffset]::Parse('2026-11-25T07:00:00+09:00')
while([DateTimeOffset]::Now -lt $deadline) {
 if(Test-Path -LiteralPath (Join-Path $Root 'cancel-sleep.flag')) { exit }
 if(Test-Path -LiteralPath (Join-Path $Root 'ready-to-sleep.flag')) { break }
 Start-Sleep -Seconds 10
}
if(Test-Path -LiteralPath (Join-Path $Root 'cancel-sleep.flag')) { exit }
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class Split20Power { [DllImport("powrprof.dll", SetLastError=true)] public static extern bool SetSuspendState(bool hibernate, bool forceCritical, bool disableWakeEvent); }'
[DateTimeOffset]::Now.ToString('o') | Set-Content -LiteralPath (Join-Path $Root 'sleep-requested.txt')
$result=[Split20Power]::SetSuspendState($false,$false,$false)
$result | Set-Content -LiteralPath (Join-Path $Root 'sleep-returned.txt')
