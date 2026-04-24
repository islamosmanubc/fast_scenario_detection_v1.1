$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
Push-Location $repoRoot
try {
Write-Host "Starting infrastructure..."
if ([string]::IsNullOrWhiteSpace($env:COMPOSE_PROFILES)) {
  docker compose up -d
} else {
  docker compose up -d --build
}
Write-Host "Start API, worker, and web in separate terminals using:"
Write-Host "  pnpm run api"
Write-Host "  pnpm run worker"
Write-Host "  pnpm run web"
if (-not [string]::IsNullOrWhiteSpace($env:COMPOSE_PROFILES)) {
  Write-Host "Docker profiles enabled via COMPOSE_PROFILES=$($env:COMPOSE_PROFILES)"
}
} finally {
  Pop-Location
}
