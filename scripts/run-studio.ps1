# scripts/run-studio.ps1
#
# One-shot launcher for the full Crucible dev stack on Windows:
#
#   1. Verifies Rust / Node / Python tooling.
#   2. Builds the Rust workspace (fail fast on broken Rust).
#   3. Sets up the Python trainer worker (deps + proto stubs +
#      editable install) on first run; starts it in the background.
#   4. Sets up the Studio (npm install) on first run.
#   5. Auto-loads all five committed sample documents via
#      `VITE_AUTOLOAD` so the window has content the moment it boots.
#   6. Runs `npm run tauri dev` in the foreground.
#   7. On exit (Ctrl-C or normal): stops the trainer worker.
#
# First run: ~5–10 minutes (npm install + Tauri target build +
# Python deps). Subsequent runs: seconds.

[CmdletBinding()]
param(
    [int] $WorkerPort = 50051,
    [switch] $SkipWorker
)

$ErrorActionPreference = 'Stop'
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')

function Require-Tool([string] $name) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "Missing required tool: $name. See README.md prerequisites."
    }
}

# ---- 1. Tooling ----
Write-Host '== Checking tooling ==' -ForegroundColor Cyan
Require-Tool 'cargo'
Require-Tool 'node'
Require-Tool 'npm'
if (-not $SkipWorker) { Require-Tool 'python' }

# ---- 2. Rust workspace ----
Write-Host '== Building Rust workspace ==' -ForegroundColor Cyan
Push-Location $repoRoot
try {
    cargo build --workspace
    if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' }
} finally {
    Pop-Location
}

# ---- 3. Python trainer worker (background) ----
$worker = $null
if (-not $SkipWorker) {
    $workerDir = Join-Path $repoRoot 'workers/trainer'
    $generatedStub = Join-Path $workerDir 'src/crucible_trainer/generated/crucible_trainer_v1_pb2.py'

    if (-not (Test-Path $generatedStub)) {
        Write-Host '== Setting up Python trainer (first-run only) ==' -ForegroundColor Cyan
        Push-Location $workerDir
        try {
            python -m pip install --quiet -r requirements-dev.txt
            if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
            python scripts/generate_stubs.py
            if ($LASTEXITCODE -ne 0) { throw 'proto stub generation failed' }
            python -m pip install --quiet -e .
            if ($LASTEXITCODE -ne 0) { throw 'pip install -e failed' }
        } finally {
            Pop-Location
        }
    }

    Write-Host "== Starting trainer worker on 127.0.0.1:$WorkerPort ==" -ForegroundColor Cyan
    $workerLog = Join-Path $env:TEMP "crucible-trainer-$WorkerPort.log"
    if (Test-Path $workerLog) { Remove-Item $workerLog -Force }
    $worker = Start-Process -PassThru -WindowStyle Hidden `
        -WorkingDirectory $workerDir `
        -FilePath 'python' `
        -ArgumentList @('-m', 'crucible_trainer', '--bind', "127.0.0.1:$WorkerPort") `
        -RedirectStandardOutput $workerLog `
        -RedirectStandardError "$workerLog.err"

    # Wait for the worker to bind. Up to ~4 s — plenty for cold starts.
    $ready = $false
    foreach ($_ in 1..20) {
        try {
            $tcp = New-Object Net.Sockets.TcpClient
            $tcp.Connect('127.0.0.1', $WorkerPort)
            $tcp.Close()
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 200
        }
    }
    if (-not $ready) {
        if ($worker -and -not $worker.HasExited) {
            Stop-Process -Id $worker.Id -Force -ErrorAction SilentlyContinue
        }
        Get-Content -Path $workerLog -ErrorAction SilentlyContinue | Write-Host
        throw "Trainer worker didn't bind on port $WorkerPort within 4s. Log: $workerLog"
    }
    Write-Host "   trainer pid=$($worker.Id), log=$workerLog" -ForegroundColor DarkGray
}

# ---- 4. Studio dev shell ----
$uiDir = Join-Path $repoRoot 'apps/ui'
$nodeModules = Join-Path $uiDir 'node_modules'
if (-not (Test-Path $nodeModules)) {
    Write-Host '== Installing Studio dependencies (first-run only, ~minutes) ==' -ForegroundColor Cyan
    Push-Location $uiDir
    try {
        npm install
        if ($LASTEXITCODE -ne 0) { throw 'npm install failed' }
    } finally {
        Pop-Location
    }
}

# ---- 5. Auto-load every committed sample document ----
$examples = Join-Path $repoRoot 'examples'
$autoload = @(
    'support.audit-pack-rich.json',
    'support.crucible.yaml',
    'support.eval.yaml',
    'support.drift.yaml',
    'support.model.yaml'
) | ForEach-Object { Join-Path $examples $_ }
$env:VITE_AUTOLOAD = $autoload -join ','

Write-Host ''
Write-Host '== Studio booting ==' -ForegroundColor Cyan
Write-Host '   Auto-loading 5 sample documents - sidebar lists them.' -ForegroundColor DarkGray
Write-Host '   Ctrl-C to stop.' -ForegroundColor DarkGray
Write-Host ''

# ---- 6. Run Tauri dev (foreground); 7. cleanup on exit ----
try {
    Push-Location $uiDir
    npm run tauri dev
} finally {
    if ($worker -and -not $worker.HasExited) {
        Write-Host ''
        Write-Host "== Stopping trainer worker (pid=$($worker.Id)) ==" -ForegroundColor Cyan
        Stop-Process -Id $worker.Id -Force -ErrorAction SilentlyContinue
    }
    Pop-Location -ErrorAction SilentlyContinue
}
