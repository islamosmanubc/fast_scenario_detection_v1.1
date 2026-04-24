$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
Push-Location $repoRoot
try {
  if ([string]::IsNullOrWhiteSpace($env:COMPOSE_PROFILES)) {
    docker compose up -d
  } else {
    docker compose up -d --build
  }
} finally {
  Pop-Location
}
