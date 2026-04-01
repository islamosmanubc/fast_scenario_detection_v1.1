$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$pythonPaths = @(
  (Join-Path $repoRoot "packages\ml-core\python"),
  (Join-Path $repoRoot "packages\config\python"),
  (Join-Path $repoRoot "packages\db\python"),
  (Join-Path $repoRoot "packages\schemas\python"),
  (Join-Path $repoRoot "apps\worker")
)
$existing = $env:PYTHONPATH
$env:PYTHONPATH = (($pythonPaths + @($existing)) | Where-Object { $_ -and $_.Trim() -ne "" }) -join ";"
$detector = $env:OBJECT_DETECTOR
if ([string]::IsNullOrWhiteSpace($detector) -or $detector.Trim().ToLowerInvariant() -eq "yolo") {
  $env:OBJECT_DETECTOR = "yolo26"
}
$workerQueue = $env:CELERY_TASK_QUEUE
if ([string]::IsNullOrWhiteSpace($workerQueue)) {
  $workerQueue = "fast_scenario_v1"
}
$hostName = if ([string]::IsNullOrWhiteSpace($env:COMPUTERNAME)) { "localhost" } else { $env:COMPUTERNAME.ToLowerInvariant() }
$workerNode = "fast-scenario-v1-$PID@$hostName"
$pythonExe = Join-Path $repoRoot "apps\worker\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
  throw "Worker venv python not found at $pythonExe"
}
Push-Location (Join-Path $repoRoot "apps\worker")
try {
  Write-Host "Starting Celery worker node '$workerNode' on queue '$workerQueue'"
  Write-Host "Object detector: $($env:OBJECT_DETECTOR)"
  & $pythonExe -m celery -A worker_app.celery_app.celery_app worker --loglevel=info --pool=solo --concurrency=1 --hostname $workerNode --queues $workerQueue
} finally {
  Pop-Location
}
