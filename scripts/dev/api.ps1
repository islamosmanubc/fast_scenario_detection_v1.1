$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$pythonPaths = @(
  (Join-Path $repoRoot "packages\ml-core\python"),
  (Join-Path $repoRoot "packages\config\python"),
  (Join-Path $repoRoot "packages\db\python"),
  (Join-Path $repoRoot "packages\schemas\python"),
  (Join-Path $repoRoot "apps\api")
)
$existing = $env:PYTHONPATH
$env:PYTHONPATH = (($pythonPaths + @($existing)) | Where-Object { $_ -and $_.Trim() -ne "" }) -join ";"
$pythonExe = Join-Path $repoRoot "apps\api\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
  throw "API venv python not found at $pythonExe"
}
Push-Location (Join-Path $repoRoot "apps\api")
try {
  & $pythonExe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
} finally {
  Pop-Location
}
