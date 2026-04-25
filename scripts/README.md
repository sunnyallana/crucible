# Scripts

Developer-facing launchers. A script earns its place here by being
run more than twice.

## `run-studio` — boot the whole stack

One command to see Crucible end-to-end: builds the Rust workspace,
starts the Python trainer worker on `127.0.0.1:50051`, sets up the
Studio (npm install on first run), launches `npm run tauri dev`
with all five committed sample documents auto-loaded into the
sidebar.

```powershell
# Windows
.\scripts\run-studio.ps1
```

```bash
# Linux / macOS
./scripts/run-studio.sh
```

First run takes 5–10 minutes (npm install + Tauri target build +
Python deps). Subsequent runs are seconds.

Ctrl-C stops the Studio in the foreground; the trainer worker is
stopped automatically on exit.

### Flags

| Flag | What it does |
|---|---|
| `-WorkerPort 50052` (PS) / `WORKER_PORT=50052 ./run-studio.sh` | Bind the trainer worker on a different port |
| `-SkipWorker` (PS) / `SKIP_WORKER=1 ./run-studio.sh` | Don't start the Python worker at all (Studio still boots; only the gRPC trainer driver in `loop run` won't work) |

### Prerequisites

| Tool | Why |
|---|---|
| Rust (stable) | Builds the workspace + the Tauri shell |
| Node 20+ | Runs Vite + the Tauri CLI |
| Python 3.11+ | Runs the trainer worker (CPU dry-run; no GPU needed) |

`protoc` ships **vendored** as a Rust build-dep — no system
install. WebView2 is built into modern Windows; macOS uses
WKWebView; Linux needs `webkit2gtk-4.1` + `libsoup3` per distro.
