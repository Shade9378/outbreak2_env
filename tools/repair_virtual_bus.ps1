param(
    [switch]$Restore,
    [string]$Report = (Join-Path $PSScriptRoot '..\derived\runtime\vigem_bus_repair.json')
)
$ErrorActionPreference = 'Stop'
$result = [ordered]@{
    recorded_utc = [DateTime]::UtcNow.ToString('o')
    target = 'ROOT\SYSTEM\0002'
    retained = 'ROOT\SYSTEM\0001'
    restore = [bool]$Restore
    physical_devices_changed = $false
    status = 'started'
}
try {
    $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Administrator approval required for this virtual-bus-only change'
    }
    foreach ($deviceId in @($result.target, $result.retained)) {
        $device = Get-PnpDevice -InstanceId $deviceId -ErrorAction Stop
        if ($device.FriendlyName -ne 'Nefarius Virtual Gamepad Emulation Bus' -or $device.Class -ne 'System') {
            throw "Refusing unexpected device identity: $deviceId"
        }
    }
    $remaining = Get-PnpDevice -InstanceId $result.retained
    if ($remaining.Status -ne 'OK') { throw 'The retained virtual bus is not healthy' }
    $result.before = @(Get-PnpDevice -InstanceId $result.target,$result.retained | Select-Object InstanceId,Status,FriendlyName)
    if ($Restore) {
        Enable-PnpDevice -InstanceId $result.target -Confirm:$false -ErrorAction Stop
    } else {
        Disable-PnpDevice -InstanceId $result.target -Confirm:$false -ErrorAction Stop
    }
    $result.after = @(Get-PnpDevice -InstanceId $result.target,$result.retained | Select-Object InstanceId,Status,FriendlyName)
    $result.problem_code = (Get-PnpDeviceProperty -InstanceId $result.target -KeyName DEVPKEY_Device_ProblemCode).Data
    $expected = if ($Restore) { 0 } else { 22 }
    if ($result.problem_code -ne $expected) { throw 'Virtual bus did not reach expected state' }
    $result.status = 'complete'
} catch {
    $result.status = 'failed'
    $result.error = $_.Exception.Message
} finally {
    $result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Report -Encoding utf8
}
if ($result.status -ne 'complete') { exit 1 }
