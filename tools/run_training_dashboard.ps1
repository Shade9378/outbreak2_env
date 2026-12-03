param(
    [string]$PythonPath,
    [int]$Port = 28011,
    [double]$Hz = 5,
    [ValidateSet('AUTO', 'EASY', 'NORMAL', 'HARD', 'VERY HARD')][string]$Difficulty = 'AUTO',
    [ValidateRange(1,4)][int]$Player = 1
)
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $taskDashboardPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if (Test-Path -LiteralPath $taskDashboardPython) { $PythonPath = $taskDashboardPython }
    else { $PythonPath = 'python' }
}
& $PythonPath (Join-Path $PSScriptRoot 'training_dashboard.py') --port $Port --hz $Hz --difficulty $Difficulty --player $Player
exit $LASTEXITCODE
