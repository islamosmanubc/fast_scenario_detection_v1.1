$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$apiProject = Join-Path $repoRoot "apps\api"
$apiPort = if ([string]::IsNullOrWhiteSpace($env:API_PORT)) { "8000" } else { $env:API_PORT }
Push-Location $apiProject
try {
  uv run --project $apiProject uvicorn app.main:app --reload --host 0.0.0.0 --port $apiPort
} finally {
  Pop-Location
}
