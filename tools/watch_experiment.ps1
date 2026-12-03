param([Parameter(Mandatory=$true)][string]$Experiment,[int]$IntervalSeconds=300)
$ErrorActionPreference='Stop'
if ($IntervalSeconds -lt 30) { throw 'Monitoring interval must be at least30seconds' }
$experimentPath=[IO.Path]::GetFullPath($Experiment)
$nextReport=[DateTime]::UtcNow
while ($true) {
    $state=Get-Content -LiteralPath (Join-Path $experimentPath 'experiment.json') -Raw | ConvertFrom-Json
    if ([DateTime]::UtcNow -ge $nextReport -or $state.status -ne 'running') {
        $updatePath=Join-Path $experimentPath 'training/updates.jsonl'
        $stepPath=Join-Path $experimentPath 'training/steps.jsonl'
        $update=$null;$step=$null
        try { if (Test-Path -LiteralPath $updatePath) { $update=Get-Content -LiteralPath $updatePath -Tail 1 | ConvertFrom-Json } } catch {}
        try { if (Test-Path -LiteralPath $stepPath) { $step=Get-Content -LiteralPath $stepPath -Tail 1 | ConvertFrom-Json } } catch {}
        $row=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');status=$state.status;stage=$state.stage;
            completed_updates=$update.update;last_decision=$step.step;system_free_bytes=(Get-PSDrive C).Free;
            output_free_bytes=(Get-PSDrive D).Free;error=$state.error}
        $json=$row | ConvertTo-Json -Depth 4 -Compress
        Add-Content -LiteralPath (Join-Path $experimentPath 'monitor.jsonl') -Value $json
        Write-Output $json
        $nextReport=[DateTime]::UtcNow.AddSeconds($IntervalSeconds)
    }
    if ($state.status -ne 'running') { break }
    Start-Sleep -Seconds 5
}
