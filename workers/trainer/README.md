# crucible-trainer

Python training worker for Crucible. Speaks the
`crucible.trainer.v1` gRPC contract defined in
[`proto/crucible-trainer-v1.proto`](../../proto/crucible-trainer-v1.proto).

## What's here today

**Phase 1 scaffolding.** The worker implements the full contract
but ships a **CPU dry-run** backend: `HealthCheck` reports
capabilities honestly (`cpu-dry-run`), and `StartTraining` emits a
scripted sequence of progress events with no real model involved.

The scaffolding is what lets the Rust-side orchestrator and the test
suite exercise the whole streaming request/response shape without
CUDA. Real training (torch + transformers + peft + accelerate) lands
in a follow-up slice once a GPU box is wired up.

## Layout

```
workers/trainer/
├── pyproject.toml               project + entry points
├── requirements-dev.txt         pinned dev deps for reproducibility + CI
├── README.md
├── src/crucible_trainer/
│   ├── __init__.py
│   ├── __main__.py              python -m crucible_trainer
│   ├── server.py                TrainerServicer implementation
│   └── generated/               gRPC stubs (gitignored, regenerated)
├── scripts/generate_stubs.py    rebuilds generated/ from the proto
└── tests/test_server.py         in-process RPC tests
```

## Build + run locally

One-shot install:

```bash
cd workers/trainer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/generate_stubs.py
pip install -e .
```

Start the server:

```bash
python -m crucible_trainer --bind 127.0.0.1:50051
```

Run the tests:

```bash
pytest
```

## Boundary rules

- The `.proto` file is the single source of truth. Whenever it
  changes, **both** Rust (tonic, eventually) and Python (grpcio,
  already) regenerate stubs. CI regenerates on every run.
- Adding a message or a field is a backward-compatible change.
  Renumbering fields or renaming messages is a breaking change —
  bump `v1` → `v2` in the proto path and ship both in parallel
  until all callers migrate.
- The worker is forward-compatible: unknown capabilities in
  `HealthCheckResponse` MUST be tolerated by callers.
