$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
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
$forceSolo = $true
if (-not [string]::IsNullOrWhiteSpace($env:CELERY_WORKER_FORCE_SOLO)) {
  $forceSolo = @("1", "true", "yes", "on").Contains($env:CELERY_WORKER_FORCE_SOLO.Trim().ToLowerInvariant())
}
$uvArgs = @(
  "run",
  "--project",
  (Join-Path $repoRoot "apps\worker"),
  "celery",
  "-A",
  "worker_app.celery_app.celery_app",
  "worker",
  "--loglevel=info",
  "--hostname",
  $workerNode,
  "--queues",
  $workerQueue,
  "--prefetch-multiplier",
  "1"
)
if ($forceSolo) {
  $uvArgs += @("--pool", "solo", "--concurrency", "1")
} elseif (-not [string]::IsNullOrWhiteSpace($env:CELERY_WORKER_CONCURRENCY)) {
  $uvArgs += @("--concurrency", $env:CELERY_WORKER_CONCURRENCY.Trim())
}
Push-Location (Join-Path $repoRoot "apps\worker")
try {
  Write-Host "Starting Celery worker node '$workerNode' on queue '$workerQueue'"
  Write-Host "Object detector: $($env:OBJECT_DETECTOR)"
  if ($forceSolo) {
    Write-Host "Worker pool: solo (single-process mode)"
  } else {
    Write-Host "Worker pool: default"
  }
  uv @uvArgs
} finally {
  Pop-Location
}
