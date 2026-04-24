$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$webPort = if ([string]::IsNullOrWhiteSpace($env:WEB_PORT)) { "3000" } else { $env:WEB_PORT }
Push-Location $repoRoot
try {
  corepack pnpm --filter @fast-scenario/web dev -- --hostname 0.0.0.0 --port $webPort
} finally {
  Pop-Location
}
