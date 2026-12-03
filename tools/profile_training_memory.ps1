param([string]$Output='derived/runtime/memory_plateau_20261124_v1',[int]$Steps=2048)
$ErrorActionPreference='Stop'
$workspacePath=[IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
Set-Location -LiteralPath $workspacePath
$profilePath=[IO.Path]::GetFullPath((Join-Path $workspacePath $Output))
if (Test-Path -LiteralPath $profilePath) { throw 'Choose a new profile output directory' }
New-Item -ItemType Directory -Path $profilePath | Out-Null
$pythonPath=Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$manifest=Get-Content derived/training/emulator/instance.json -Raw | ConvertFrom-Json
$samplePath=Join-Path $profilePath 'samples.jsonl'
$report=[ordered]@{status='running';steps_per_device=$Steps;devices=@();note='Fresh runs, same slot3/semantic/state/outcome; no simultaneous model processes'}
function Sample-Memory($device,$runOutput) {
    $memory=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $processes=@()
    foreach ($entry in Get-CimInstance Win32_Process -Filter "Name='python.exe'") {
        if ($entry.CommandLine -and $entry.CommandLine.Contains($runOutput)) {
            $owned=Get-Process -Id $entry.ProcessId -ErrorAction SilentlyContinue
            if ($owned) {
                $role=if ($entry.CommandLine.Contains('tools.train_online')) {'trainer'} else {'launcher'}
                $processes+=@{role=$role;pid=$entry.ProcessId;private_bytes=$owned.PrivateMemorySize64;working_set_bytes=$owned.WorkingSet64;cpu_seconds=$owned.CPU}
            }
        }
    }
    $config=Get-Content -LiteralPath $manifest.environment_config -Raw | ConvertFrom-Json
    $emulator=Get-Process -Id $config.local_pad.consumer_pid -ErrorAction SilentlyContinue
    if ($emulator -and $emulator.Path -eq $manifest.executable) {
        $processes+=@{role='emulator';pid=$emulator.Id;private_bytes=$emulator.PrivateMemorySize64;working_set_bytes=$emulator.WorkingSet64;cpu_seconds=$emulator.CPU}
    }
    $row=@{unix_ms=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds();device=$device;processes=$processes;
        system_committed_bytes=$memory.CommittedBytes;system_commit_limit_bytes=$memory.CommitLimit;available_physical_bytes=$memory.AvailableBytes;
        system_free_bytes=(Get-PSDrive C).Free;output_free_bytes=(Get-PSDrive D).Free}
    $row | ConvertTo-Json -Depth 6 -Compress | Add-Content -LiteralPath $samplePath
}
foreach ($device in @('cpu','cuda')) {
    $runOutput=Join-Path $profilePath $device
    Sample-Memory ($device+'_baseline') $runOutput
    $startInfo=[Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName=$pythonPath;$startInfo.WorkingDirectory=$workspacePath
    $startInfo.UseShellExecute=$false;$startInfo.CreateNoWindow=$true
    $startInfo.RedirectStandardOutput=$true;$startInfo.RedirectStandardError=$true
    foreach ($value in @('tools/project.py','tools.train_session','--steps',"$Steps",'--output',$runOutput,'--device',$device,
        '--speed','100','--reward-mode','outcome','--action-set','semantic','--observation-mode','state','--max-seconds','600')) {
        $startInfo.ArgumentList.Add($value)
    }
    $worker=[Diagnostics.Process]::new();$worker.StartInfo=$startInfo
    $null=$worker.Start();$stdout=$worker.StandardOutput.ReadToEndAsync();$stderr=$worker.StandardError.ReadToEndAsync()
    Write-Output "Profiling $device"
    while (-not $worker.HasExited) { Sample-Memory $device $runOutput;Start-Sleep -Seconds 2 }
    $worker.WaitForExit()
    $stdout.Result | Set-Content -LiteralPath (Join-Path $profilePath ($device+'_console.txt'))
    $stderr.Result | Set-Content -LiteralPath (Join-Path $profilePath ($device+'_stderr.txt'))
    Sample-Memory ($device+'_cleanup') $runOutput
    $summaryPath=Join-Path $runOutput 'summary.json'
    $summary=if (Test-Path -LiteralPath $summaryPath) { Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json } else {$null}
    $report.devices+=@{device=$device;exit_code=$worker.ExitCode;summary=$summary}
    $report | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $profilePath 'profile.json')
    Write-Output ("Finished {0}: {1} decisions, status {2}" -f $device,$summary.steps_this_run,$summary.status)
}
$report.status='complete'
$report | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $profilePath 'profile.json')
