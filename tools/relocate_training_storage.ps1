param(
    [string]$StorageRoot = 'D:\pcsx_rl_storage\pcsx_rl_20261124',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$workspaceRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot)).TrimEnd('\')
$storageRootPath = [System.IO.Path]::GetFullPath($StorageRoot).TrimEnd('\')
if (-not $storageRootPath.StartsWith('D:\pcsx_rl_storage\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Storage target must stay inside the named D: storage directory'
}
$previousReport = $null
if (Test-Path -LiteralPath $storageRootPath) {
    if (-not $Resume) { throw 'Use a new storage target directory or resume the owned migration' }
    $previousReport = Get-Content -LiteralPath (Join-Path $storageRootPath 'relocation.json') -Raw | ConvertFrom-Json
    if ($previousReport.Workspace -ne $workspaceRoot -or $previousReport.StorageRoot -ne $storageRootPath) { throw 'Existing migration belongs to a different workspace' }
}
$pythonProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' })
if ($pythonProcesses.Count) { throw 'Close Python processes before relocating loaded dependencies' }
$relativePaths = @('derived\training','derived\runtime','.training_cuda_deps','.training_deps','.offline_deps','.cleanrl_deps')
$plan = foreach ($relative in $relativePaths) {
    $source = [System.IO.Path]::GetFullPath((Join-Path $workspaceRoot $relative))
    $destination = [System.IO.Path]::GetFullPath((Join-Path $storageRootPath $relative))
    $backup = $source + '.storage_backup_20261124'
    if (-not $source.StartsWith($workspaceRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or
        -not $backup.StartsWith($workspaceRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or
        -not $destination.StartsWith($storageRootPath+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Path containment check failed' }
    $item = Get-Item -LiteralPath $source
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        if ($Resume -and $item.LinkType -eq 'Junction' -and [System.IO.Path]::GetFullPath([string](@($item.Target)[0])).TrimEnd('\') -eq $destination) { continue }
        throw "Source already redirects: $source"
    }
    if (Test-Path -LiteralPath $backup) { throw "Backup path already exists: $backup" }
    [pscustomobject]@{ Source=$source; Destination=$destination; Backup=$backup; Relative=$relative }
}
New-Item -ItemType Directory -Path $storageRootPath -Force | Out-Null
$reportPath = Join-Path $storageRootPath 'relocation.json'
$report = [ordered]@{ Workspace=$workspaceRoot; StorageRoot=$storageRootPath; StartedUtc=[DateTime]::UtcNow.ToString('o'); Status='running'; Folders=@() }
if ($previousReport) { $report.Folders = @($previousReport.Folders) }
function Save-Report { $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8 }
Save-Report
try {
    foreach ($entry in $plan) {
        Write-Output ("Copying " + $entry.Relative)
        New-Item -ItemType Directory -Path (Split-Path -Parent $entry.Destination) -Force | Out-Null
        $copyLog = Join-Path $storageRootPath (($entry.Relative -replace '[\\.]','_')+'.copy.log')
        & robocopy $entry.Source $entry.Destination /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /XJ /MT:8 /NP /NFL /NDL "/LOG:$copyLog" | Out-Null
        if ($LASTEXITCODE -lt 0 -or $LASTEXITCODE -ge 8) { throw "Copy failed: $($entry.Relative); inspect $copyLog" }
        $sourceFiles = @(Get-ChildItem -LiteralPath $entry.Source -Recurse -File -Force)
        $destinationFiles = @(Get-ChildItem -LiteralPath $entry.Destination -Recurse -File -Force)
        if ($sourceFiles.Count -ne $destinationFiles.Count) { throw "File counts differ: $($entry.Relative)" }
        [long]$bytes = 0
        foreach ($file in $sourceFiles) {
            $relativeFile = $file.FullName.Substring($entry.Source.Length+1)
            $copiedFile = Join-Path $entry.Destination $relativeFile
            if ((Get-Item -LiteralPath $copiedFile).Length -ne $file.Length) { throw "Copied size differs: $relativeFile" }
            if ((Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne
                (Get-FileHash -LiteralPath $copiedFile -Algorithm SHA256).Hash) { throw "Copied hash differs: $relativeFile" }
            $bytes += $file.Length
        }
        Write-Output ("Verified {0}: {1} files, {2:N2} GiB" -f $entry.Relative,$sourceFiles.Count,($bytes/1GB))
        Rename-Item -LiteralPath $entry.Source -NewName (Split-Path -Leaf $entry.Backup)
        try {
            New-Item -ItemType Junction -Path $entry.Source -Value $entry.Destination | Out-Null
            $link = Get-Item -LiteralPath $entry.Source
            if ($link.LinkType -ne 'Junction' -or [System.IO.Path]::GetFullPath([string](@($link.Target)[0])).TrimEnd('\') -ne $entry.Destination) {
                throw 'Junction verification failed'
            }
        } catch {
            if (Test-Path -LiteralPath $entry.Source) {
                $failedLink = Get-Item -LiteralPath $entry.Source
                if ($failedLink.LinkType -eq 'Junction') { [IO.Directory]::Delete($entry.Source) }
            }
            if (-not (Test-Path -LiteralPath $entry.Source)) {
                Rename-Item -LiteralPath $entry.Backup -NewName (Split-Path -Leaf $entry.Source)
            }
            throw
        }
        if (-not $entry.Backup.StartsWith($workspaceRoot+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Backup deletion target escaped workspace' }
        Remove-Item -LiteralPath $entry.Backup -Recurse -Force
        $report.Folders += [ordered]@{ Source=$entry.Source; Destination=$entry.Destination; Bytes=$bytes; Files=$sourceFiles.Count; Sha256Verified=$true; JunctionVerified=$true; OriginalCopyRemoved=$true }
        Save-Report
        Write-Output ("Reclaimed C: space for " + $entry.Relative)
    }
    $report.Status = 'complete'
} catch {
    $report.Status = 'failed'; $report.Error = $_.Exception.Message
    throw
} finally {
    $report.FinishedUtc = [DateTime]::UtcNow.ToString('o')
    Save-Report
}
