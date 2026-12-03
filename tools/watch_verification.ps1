param(
    [int]$Port = 28011,
    [double]$Seconds = 7200,
    [double]$Hz = 60,
    [string]$Output = ''
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimePython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$venvPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $runtimePython) { $observerPython = $runtimePython }
elseif (Test-Path -LiteralPath $venvPython) { $observerPython = $venvPython }
else { $observerPython = (Get-Command python -ErrorAction Stop).Source }
if (-not $Output) { $Output = 'derived/runtime/manual_verification_' + (Get-Date -Format 'yyyyMMdd_HHmmss') }
$arguments = @('tools/project.py','tools.observe_episode_verification','--port',"$Port",'--seconds',"$Seconds",'--hz',"$Hz",'--output',$Output)
Push-Location -LiteralPath $projectRoot
try { & $observerPython @arguments; $resultCode = $LASTEXITCODE }
finally { Pop-Location }
exit $resultCode
