# Registers a daily Windows Task Scheduler job to refresh Mutual Fund RAG data at 06:00 AM.
param(
    [string]$TaskName = "MutualFundRAG_DailyRefresh",
    [string]$Time = "06:00"
)

$ProjectDir = Split-Path -Parent $PSScriptRoot
$PythonExe = (Get-Command python).Source
$ScriptPath = Join-Path $ProjectDir "scheduler_run.py"
$ActionCmd = "`"$PythonExe`" `"$ScriptPath`" --run-once"

Write-Host "Registering scheduled task '$TaskName' daily at $Time..."
schtasks /Create /TN $TaskName /TR $ActionCmd /SC DAILY /ST $Time /F
if ($LASTEXITCODE -eq 0) {
    Write-Host "Scheduled task '$TaskName' registered successfully."
} else {
    Write-Error "Failed to register scheduled task (exit code $LASTEXITCODE)."
}
