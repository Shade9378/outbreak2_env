param(
    [string]$PythonPath,
    [int]$Port = 28011,
    [double]$Hz = 5,
    [string]$Scenario
)

$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $taskBundledPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if (Test-Path -LiteralPath $taskBundledPython) {
        $PythonPath = $taskBundledPython
    } else {
        $PythonPath = 'python'
    }
}
$taskViewerArguments = @('--port', $Port, '--hz', $Hz)
if ($Scenario) { $taskViewerArguments += @('--scenario', $Scenario) }
& $PythonPath (Join-Path $PSScriptRoot 'r020_validation_viewer.py') @taskViewerArguments
exit $LASTEXITCODE
