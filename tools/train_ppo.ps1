param(
    [int]$Steps = 500000,
    [ValidateSet('raw','semantic')][string]$ActionSet = 'semantic',
    [ValidateSet('state','visual','hybrid')][string]$ObservationMode = 'state',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [string]$Output = '',
    [string]$Resume = '',
    [ValidateSet('','game_score','outcome')][string]$RewardMode = '',
    [int]$MaxSeconds = 172800,
    [double]$CheckpointSeconds = 300,
    [double]$Speed = 1,
    [switch]$FullStepLogging,
    [switch]$LegacyRawButtons,
    [switch]$AllowRawPause
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimePython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$venvPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $runtimePython) { $trainingPython = $runtimePython }
elseif (Test-Path -LiteralPath $venvPython) { $trainingPython = $venvPython }
else { $trainingPython = (Get-Command python -ErrorAction Stop).Source }
if (-not $Output) { $Output = 'derived/training/wild_things_' + (Get-Date -Format 'yyyyMMdd_HHmmss') }
$arguments = @('tools/project.py','tools.train_session','--steps',"$Steps",'--action-set',$ActionSet,
    '--observation-mode',$ObservationMode,'--device',$Device,'--output',$Output,'--max-seconds',"$MaxSeconds")
$arguments += @('--checkpoint-seconds',"$CheckpointSeconds")
$arguments += @('--speed',"$Speed")
if ($FullStepLogging) { $arguments += '--full-step-logging' }
if ($Resume) { $arguments += @('--resume',$Resume) }
if ($RewardMode) { $arguments += @('--reward-mode',$RewardMode) }
if ($LegacyRawButtons) { $arguments += '--legacy-raw-buttons' }
if ($AllowRawPause) { $arguments += '--allow-raw-pause' }
Push-Location -LiteralPath $projectRoot
try { & $trainingPython @arguments; $resultCode = $LASTEXITCODE }
finally { Pop-Location }
exit $resultCode
