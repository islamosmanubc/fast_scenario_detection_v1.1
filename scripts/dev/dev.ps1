$ErrorActionPreference = "Stop"
Write-Host "Starting infrastructure..."
docker compose up -d
Write-Host "Start API, worker, and web in separate terminals using:"
Write-Host "  npm run api"
Write-Host "  npm run worker"
Write-Host "  npm run web"
