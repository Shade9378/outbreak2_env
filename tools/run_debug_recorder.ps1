param(
    [string]$PythonPath,
    [switch]$InstallDependencies,
    [int]$Port = 28011,
    [int]$Fps = 30,
    [double]$Hz = 5,
    [ValidateSet('tank','modern')][string]$ActionMode = 'modern',
    [int]$Player = 1
)
$ErrorActionPreference = 'Stop'
$taskRecorderRoot = Split-Path -Parent $PSScriptRoot
if (-not $PythonPath) {
    $taskRecorderPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if (Test-Path -LiteralPath $taskRecorderPython) { $PythonPath = $taskRecorderPython }
    else { $PythonPath = 'python' }
}
if ($InstallDependencies) {
    & $PythonPath -m pip install --target (Join-Path $taskRecorderRoot '.recorder_deps') -r (Join-Path $taskRecorderRoot 'requirements-recorder.txt')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $PythonPath (Join-Path $PSScriptRoot 'record_demonstration.py') --port $Port --fps $Fps --hz $Hz --player $Player --action-mode $ActionMode
exit $LASTEXITCODE
