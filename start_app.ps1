Write-Host "Starting Aurelius Markets (Backend + Frontend)..." -ForegroundColor Green

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $scriptRoot "backend"
$frontendDir = Join-Path $scriptRoot "frontend"

$backendJob = Start-Process -FilePath (Join-Path $backendDir ".venv\Scripts\python.exe") `
  -ArgumentList "run_backend.py" `
  -WorkingDirectory $backendDir `
  -PassThru

$frontendJob = Start-Process -FilePath "npm" `
  -ArgumentList "run", "dev" `
  -WorkingDirectory $frontendDir `
  -PassThru

Write-Host "Backend API running on http://127.0.0.1:8000 (Docs: http://127.0.0.1:8000/docs)" -ForegroundColor Cyan
Write-Host "Frontend Dashboard running on http://localhost:5173" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop watching, or close the spawned terminal windows." -ForegroundColor Yellow
