param([string]$Compiler='gcc',[string]$Instance='derived/training/emulator/instance.json')
$ErrorActionPreference='Stop'
$workspacePath=[IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$manifestPath=Join-Path $workspacePath $Instance
$manifest=Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$targetPath=Join-Path $workspacePath 'derived/pcsx2_input_isolated'
$runningOwned=@(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq (Join-Path $targetPath 'pcsx2-qt.exe') })
if ($runningOwned.Count) { throw 'Stop the private emulator before rebuilding its input adapter' }
$sourcePath=Split-Path -Parent $manifest.executable
if ($sourcePath -eq $targetPath) { $sourcePath=$manifest.original_executable | Split-Path -Parent }
if (-not $targetPath.StartsWith($workspacePath+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Target escaped workspace' }
New-Item -ItemType Directory -Path $targetPath -Force | Out-Null
foreach ($file in Get-ChildItem -LiteralPath $sourcePath -File) {
    if ($file.Extension -eq '.log') { continue }
    Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $targetPath $file.Name) -Force
}
foreach ($folder in @('resources','QtPlugins','translations','D3D12')) {
    $linkPath=Join-Path $targetPath $folder
    if (-not (Test-Path -LiteralPath $linkPath)) { New-Item -ItemType Junction -Path $linkPath -Value (Join-Path $sourcePath $folder) | Out-Null }
}
& $Compiler -shared -O2 -static-libgcc -o (Join-Path $targetPath 'xinput1_3.dll') (Join-Path $PSScriptRoot 'native/local_xinput.c')
if ($LASTEXITCODE) { throw 'Local input adapter compilation failed' }
$config=Get-Content -LiteralPath $manifest.environment_config -Raw | ConvertFrom-Json
$config | Add-Member -Force NoteProperty input_backend 'local_shared'
$config | Add-Member -Force NoteProperty local_pad ([ordered]@{name=('Local\PCSX_RL_'+[guid]::NewGuid().ToString('N'));consumer_pid=1})
$config | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $manifest.environment_config -Encoding utf8NoBOM
if (-not $manifest.PSObject.Properties['original_executable']) { $manifest | Add-Member NoteProperty original_executable $manifest.executable }
$manifest.executable=Join-Path $targetPath 'pcsx2-qt.exe'
$manifest | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $manifestPath -Encoding utf8NoBOM
Write-Output 'Private local input adapter prepared; original emulator and controllers unchanged'
