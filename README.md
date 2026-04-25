# Crucible

> *Your LLM stays in spec and in compliance, automatically, as your data changes.*

**Crucible** is a closed-loop LLMOps platform for regulated industries —
banking, healthcare, legal, government, defense. Fine-tuning a model is
table stakes in 2026. The hard part is keeping that model **correct** and
**compliant** as the world around it changes — and proving it to a
regulator on demand.

[`PLAN.md`](./PLAN.md) is the canonical source of truth: thesis,
competitive analysis, architecture, phased roadmap, go-to-market.

---

## The loop

```
                     ┌─────────────────────────────────┐
                     │                                 │
                     ▼                                 │
                  drift?                               │
                     │                                 │
            ┌────────┴────────┐                        │
            │                 │                        │
        retrain ─► eval ─► promote ─► audit pack ──────┘
                                       (signed,
                                        regulator-
                                        ready)
```

Every step is automated. **No human in the hot path** for the promotion
decision — but every promotion leaves a signed audit trail an EU AI Act
or SR 11-7 auditor accepts on first read.

| Step | What Crucible owns |
|------|---------------------|
| **Drift** | LLM-native signals — embedding MMD, eval-score PSI, null-rate, feedback-score — over sliding windows with cooldown enforcement |
| **Retrain** | Spawned on a drift trip or schedule; Python worker (PyTorch / HF Transformers / PEFT) behind a stable gRPC contract |
| **Eval** | Per-golden, per-metric scoring against a versioned eval set. Local operators (ExactMatch / SetMembership / Regex / ToolCallMatch / ROUGE / BLEU) ship in pure Rust; LLM-judge / embedding-similarity / BertScore are pluggable |
| **Promote** | Paired-bootstrap CI for *must-beat* checks; point comparison for *must-not-regress* guardrails. Hard guardrail trip rejects even when must-beat passes |
| **Audit pack** | Article 11 Annex IV / SR 11-7 / ISO 42001 typed slots — model card, data provenance, training config, promotion history, revert instructions — emitted as canonical JSON, byte-reproducible, signed with ed25519 |

---

## What's different

A **half-dozen vendors do pieces of this** — fine-tuning UIs (Unsloth, H2O
LLM Studio, Predibase), drift monitors (Arize, Fiddler, WhyLabs),
governance overlays (Credo AI, Holistic AI). None do the whole loop. None
emit the regulator-facing artifact as a *byproduct of the
training-and-promotion process* rather than a separate document an
operator hand-assembles after the fact.

In a regulated procurement, "the audit pack is reconstructed monthly by
the model risk team" is the line item that loses the deal. Crucible's
position is that the audit pack is **the thing**, and the loop exists to
make emitting it cheap, fast, and trustworthy.

---

## Status

The platform is built around **eight production-grade slices** that each
ship with full test coverage, CI guards, and operator-facing
documentation:

| Slice | What ships | State |
|---|---|---|
| Phase 0 — Foundations | Cargo workspace, validators, CI (fmt + clippy + schema-diff + smoke), dual MIT/Apache license | ✅ |
| Phase 2 — Eval types | `EvalSet` / `Golden` / `Metric` (9 variants); validation; YAML examples | ✅ |
| Phase 4 — Promotion engine | Paired-bootstrap CI on must-beat; guardrail point comparison; deterministic SplitMix64 seed; `promote-check` CLI | ✅ |
| Phase 4 — Drift kernel | `mmd_rbf` / `psi` / `null_rate` / `feedback_score`; streaming engine with sliding windows, cooldown, time + sample-count eviction; `drift-check` CLI | ✅ |
| Phase 6 — Audit packs | ed25519-signed canonical JSON; byte-reproducible; Article 11 Annex IV typed slots (data provenance / training config / promotion history / revert instructions); `audit emit` / `audit verify` CLI | ✅ |
| Phase 1 — Worker boundary | gRPC contract (`crucible.trainer.v1`); Python worker with CPU dry-run backend; Rust-side `TrainerClient` + `GrpcTrainer` driver; cross-language CI | ✅ |
| Phase 5 — Registry | File-backed audit-pack store + champion alias swap; idempotent on bytes; `prepare_lineage` for chain-of-promotions in every emitted pack | ✅ |
| Phase 3 — Studio (UI) | Tauri 2 + React + TypeScript desktop app; read-only viewers for all five document types; multi-document sidebar | ✅ |

**Eval operators shipped (CPU-only):** ExactMatch, SetMembership, Regex,
ToolCallMatch, ROUGE-1/2/L, BLEU-4. **Pluggable but not shipped:**
LlmJudge (needs an LLM), EmbeddingSimilarity (needs an embedding model),
BertScore (needs a BERT-family scoring model).

**What's deliberately deferred:** real GPU-backed training (the Python
worker today is a CPU dry-run honest about being one); MLflow / Temporal
integration; mTLS on the gRPC boundary; PDF audit-pack rendering;
key-management UX for signature verification.

**Test count today:** 172 Rust tests across 5 crates, 9 Python pytest,
2 cross-language integration tests. CI runs on Ubuntu / macOS / Windows;
`cargo clippy -D warnings` clean.

---

## Quick start

### Prerequisites

| | |
|---|---|
| Rust | stable toolchain (pinned in `rust-toolchain.toml`) |
| Python | 3.11+ for the trainer worker (CPU dry-run; no GPU needed) |
| Node | 20+ if you want to run the Studio UI |
| `protoc` | Ships **vendored** as a Rust build-dep — no system install |

### CLI walk-through

```bash
# Validate every shipped fixture
cargo run --bin crucible -- validate         examples/support.crucible.yaml
cargo run --bin crucible -- eval-validate    examples/support.eval.yaml

# Promotion rule decision (paired-bootstrap CI)
cargo run --bin crucible -- promote-check \
  examples/support.model.yaml \
  examples/support.champion-scores.json \
  examples/support.challenger-scores.json

# Drift check (one-shot over two windows)
cargo run --bin crucible -- drift-check \
  examples/support.drift.yaml \
  examples/support.drift-reference.json \
  examples/support.drift-current.json

# Full closed loop end-to-end (CPU only — fixed trainer + local evaluator)
cargo run --bin crucible -- loop run \
  --config examples/support.loop-local.yaml

# Verify the resulting signed audit pack
cargo run --bin crucible -- audit verify \
  examples/support.loop-local-audit-pack.json \
  examples/support.loop-local-audit-pack.json.sig \
  --verifying-key examples/audit-verifying.key

# After a `loop run --config support.loop-registry.yaml`, inspect what
# the orchestrator put in the registry:
cargo run --bin crucible -- registry list   --root examples/support-registry
cargo run --bin crucible -- registry champion get --root examples/support-registry support-triage
cargo run --bin crucible -- registry walk   --root examples/support-registry support-triage
```

### Production hardening

**Deadline propagation.** `loop run`'s `trainer.kind: grpc` block
accepts three independent deadlines: `connectTimeoutSecs` (dial),
`requestDeadlineSecs` (initial RPC, propagated to the server via
`grpc-timeout`), and `eventDeadlineSecs` (per-event stall — fires on
a stalled stream even when the connection is alive). Timeouts map to
typed `TrainingDriverError` with `recoverable: true` so the
orchestrator can branch on retry policy. `crucible trainer health`
also accepts `--timeout-secs`.

**Keyring-backed signing.** The signing key for `audit emit` and
`loop run` is referenced as a URI:

| Form | Source |
|---|---|
| `./audit-signing.key` (bare path) | filesystem |
| `file:./audit-signing.key` | filesystem (explicit) |
| `keyring:<service>:<account>` | OS-native keyring (Windows Credential Manager / macOS Keychain / linux-keyutils) |

Mint a fresh ed25519 keypair into the OS keyring with:

```bash
cargo run --bin crucible -- audit keygen \
  --verifying-key-out path/to/verifying.key \
  --keyring crucible-prod:default
# verifying.key (public) is safe to commit / distribute
# the signing key (private) lives in the OS keyring only
```

`--signing-key-out <path>` is also accepted for filesystem storage;
at least one destination must be set, and existing files are not
overwritten without `--force`.

**mTLS on the gRPC trainer boundary.** Both the Rust client and the
Python worker support mutual TLS:

```bash
# Mint a dev PKI (CA + server + client certs):
cargo run --example gen_test_certs -- examples/tls

# Run the worker with mTLS required:
python -m crucible_trainer \
  --bind 127.0.0.1:50443 \
  --tls-server-cert examples/tls/server.crt \
  --tls-server-key  examples/tls/server.key \
  --tls-client-ca   examples/tls/ca.crt

# Run the loop with mTLS:
cargo run --bin crucible -- loop run \
  --config examples/support.loop-grpc-mtls.yaml
```

The committed PEMs under `examples/tls/` are dev fixtures —
production deployments substitute their own PKI. The loop YAML's
`trainer.tls` block carries the three PEM paths plus an optional
`domainName` SAN override for IP-dialed deployments.

### Prometheus metrics

`loop run` accepts an optional `--metrics-addr <host:port>` flag. When set,
the CLI exposes a Prometheus scrape endpoint on `/metrics` for the duration
of the run, then **stays alive on Ctrl-C** so a scraper can pull the final
counters before the process exits. When omitted, every metric macro is a
no-op — zero overhead for one-shot CLI runs.

```bash
cargo run --bin crucible -- loop run \
  --config examples/support.loop.yaml \
  --metrics-addr 127.0.0.1:9099 &
curl -s http://127.0.0.1:9099/metrics
# Ctrl-C the loop process to shut down the exporter.
```

| Metric | Type | Labels |
|---|---|---|
| `crucible_loop_runs_total` | counter | `outcome` ∈ {`no_drift`, `training_failed`, `eval_failed`, `promoted`, `rejected`, `needs_review`} |
| `crucible_loop_phases_total` | counter | `phase` ∈ {`drift_check`, `train`, `eval`, `promote`, `audit`} × `outcome` ∈ {`ok`, `failed`} |
| `crucible_loop_phase_duration_seconds` | summary | `phase` (same set as above) |
| `crucible_promotions_total` | counter | `decision` ∈ {`promote`, `reject`, `needs_review`} |
| `crucible_drift_evaluations_total` | counter | `outcome` ∈ {`tripped`, `insufficient`, `ok`} |
| `crucible_drift_signal_value` | gauge | `signal`, `kind` |
| `crucible_drift_signal_trips_total` | counter | `signal`, `kind` |
| `crucible_audit_packs_emitted_total` | counter | (none) |

### Studio (desktop UI)

```bash
cd apps/ui
npm install                   # ~150–200 MB; ~minutes
npm run tauri dev             # opens a window
```

Or use the bundled dev script:

```powershell
# from the repo root, on Windows
.\scripts\run-studio.ps1
```

The Studio renders all five Crucible document types: signed audit packs,
pipelines (with React Flow canvas), eval sets, drift documents, promotion
rules. Open multiple at once via the sidebar.

---

## Repository layout

```
crucible/
├── PLAN.md                  authoritative roadmap + architecture
├── README.md                this file
├── Cargo.toml               Rust workspace
├── rust-toolchain.toml      pinned stable
├── crates/
│   ├── crucible-core/       types + validators (pipeline, eval, drift, promotion, audit)
│   ├── crucible-cli/        `crucible <verb>` — validate / promote-check / drift-check / audit emit+verify / trainer health / loop run
│   ├── crucible-evaluator/  metric operator implementations + LocalEvalDriver
│   ├── crucible-loop/       orchestrator — execute_loop stitches drift → train → eval → promote → audit
│   ├── crucible-registry/   file-backed audit-pack store + champion alias + prepare_lineage
│   ├── crucible-testkit/    fixture loaders shared across tests
│   └── crucible-worker-client/  tonic-generated Trainer gRPC client + tracing
├── workers/
│   └── trainer/             Python trainer worker (CPU dry-run; real torch/transformers when a GPU lands)
├── proto/
│   └── crucible-trainer-v1.proto  gRPC contract — single source of truth across Rust + Python
├── apps/
│   └── ui/                  Crucible Studio — Tauri 2 + Vite + React + TypeScript
├── examples/                runnable end-to-end fixtures with committed signed audit packs
├── schemas/                 JSON Schemas auto-generated from Rust types; CI guards drift
├── scripts/                 dev launchers (incl. `run-studio.ps1`)
└── .github/workflows/ci.yml multi-OS Rust + Python + cross-lang + schema-diff CI
```

Generated artifacts (`target/`, `node_modules/`, `gen/`, runtime
registry state, generated proto stubs) are gitignored.

---

## Architecture

```
   ┌─────────────────────────────────────────────────────────────────┐
   │                       Crucible Studio (Tauri 2)                 │
   │   document viewer · canvas · diff · sidebar — read-only today   │
   └────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │                            crucible CLI                         │
   │   validate · promote-check · drift-check · audit · loop · trainer
   └────────────────────────────┬────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        │                       │                       │
        ▼                       ▼                       ▼
   ┌──────────┐         ┌─────────────┐         ┌─────────────┐
   │ crucible │         │  crucible-  │         │  crucible-  │
   │  -core   │         │    loop     │         │  registry   │
   │ types +  │         │   stitches  │         │  file-backed│
   │   math   │         │   the loop  │         │ pack store  │
   └──────────┘         └──────┬──────┘         └─────────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
              ▼                ▼                ▼
       ┌─────────────┐  ┌──────────────┐  ┌──────────────┐
       │  crucible-  │  │  crucible-   │  │ crucible-    │
       │  evaluator  │  │ worker-      │  │ core::audit  │
       │ (local ops) │  │ client       │  │ (sign/verify)│
       └─────────────┘  └──────┬───────┘  └──────────────┘
                               │ gRPC (UDS / TCP / mTLS)
                               ▼
                        ┌──────────────┐
                        │   workers/   │
                        │   trainer    │
                        │ (Python; CPU │
                        │  dry-run for │
                        │  now)        │
                        └──────────────┘
```

**Rust owns** the orchestrator, drift engine, promotion engine, audit-
pack generator, registry, signing, the CLI, and the Tauri shell.
**Python owns** training (because torch + transformers + peft +
accelerate + trl + deepspeed + vllm have no real Rust equivalent). The
boundary is a single gRPC contract — `proto/crucible-trainer-v1.proto`.

See [`PLAN.md`](./PLAN.md) §5 for the full stack-partition rationale.

---

## Production discipline

These invariants are enforced in code and CI, not just documented:

- **Byte-reproducibility** of every audit pack — the `BTreeMap`-only
  field discipline + `serde_json` (ryu floats) + RFC-8032 deterministic
  ed25519 + caller-supplied `createdAt` mean two emits of the same
  logical event byte-match. Three CI smoke steps re-emit committed
  packs and `diff` to catch regressions.
- **Determinism end-to-end** — paired-bootstrap CI in promotion uses a
  fixed seed (`SplitMix64(0x0C8D_0CA7_C0FF_EE42)`); the streaming drift
  engine never reads `SystemTime::now`; the orchestrator surfaces no
  wall-clock side channels.
- **Typed errors** — every failure mode has an enum variant. `#[from]`
  source-chains across crate boundaries; `anyhow::Chain` walks cleanly
  to root. CLI exit codes encode operational vs decision outcomes
  distinctly (0 = clean / 2 = decision-against / 3 = needs-review /
  4 = training-failed / 5 = eval-failed).
- **Fail closed** — eval operators that need infrastructure that
  doesn't exist yet (LlmJudge, EmbeddingSimilarity, BertScore)
  explicitly raise `EvalOpError::Unimplemented`. The orchestrator
  surfaces it as `EvalDriverError`. No silent 0.0 / 1.0 scoring on
  unguarded paths.
- **No phase N+1 until N is green** is consciously relaxed for the
  USP-carrying slices (we shipped Phase 4 + Phase 6 before Phase 1
  because GPU access wasn't available); call-out preserved in
  `PLAN.md` §20.

---

## Roadmap

The next CPU-runnable items, in priority order:

1. **Schema-driven editing forms in Studio** — start with the
   simplest doc type, generalize from there. JSON-Schema-to-form is
   non-trivial because of the internally-tagged enums.
2. **Eval workbench** — per-metric score histograms, golden diff,
   judge-output inspection. Phase 2's UI surface.
3. **Tauri release-bundle hardening** — icons, code-signing identity,
   MSI/DMG/AppImage targets.
4. **`registry` CLI verbs** — `registry put` / `get` / `champion
   get/set` / `list` / `walk` for human inspection.
5. **Operator hardening** — keyring rotation UX, signed cert pinning
   for the trainer boundary, audit-pack rendering to PDF.

GPU-gated:

- **Real training in the Python worker** — torch + transformers + peft
  + accelerate + trl + deepspeed + vllm. The wire contract + driver
  shim are already in place; the change is at most internal.
- **LlmJudge / EmbeddingSimilarity / BertScore** eval operators —
  each needs an external model worker.

---

## License

Dual MIT / Apache-2.0 at the user's option. See [`LICENSE-MIT`](./LICENSE-MIT)
and [`LICENSE-APACHE`](./LICENSE-APACHE).

---

## Working name

*Crucible* is a placeholder. The product name will land alongside the
first design-partner agreement.
