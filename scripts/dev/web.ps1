$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$webProject = Join-Path $repoRoot "apps\web"
$webPort = if ([string]::IsNullOrWhiteSpace($env:WEB_PORT)) { "3000" } else { $env:WEB_PORT }

$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCommand -and $env:NODE_OPTIONS -notmatch "(^|\s)--no-experimental-webstorage(\s|$)") {
  & $nodeCommand.Source --no-experimental-webstorage -e "" *> $null
  if ($LASTEXITCODE -eq 0) {
    $env:NODE_OPTIONS = if ([string]::IsNullOrWhiteSpace($env:NODE_OPTIONS)) {
      "--no-experimental-webstorage"
    } else {
      "$env:NODE_OPTIONS --no-experimental-webstorage"
    }
  }
}

Push-Location $webProject
try {
  corepack pnpm exec next dev --hostname 0.0.0.0 --port $webPort
} finally {
  Pop-Location
}
