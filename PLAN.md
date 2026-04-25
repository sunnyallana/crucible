# Crucible — Implementation Plan

**Working name** — *Crucible* (placeholder).

**One-liner** — *Your LLM stays in spec and in compliance,
automatically, as your data changes.*

This document is the living source of truth for architecture and
roadmap. Edit as we learn.

> **Thesis (revised after competitor research, Apr 2026):** the
> fine-tuning layer of this market is commoditized — Unsloth,
> H2O LLM Studio, LlamaFactory, Databricks Mosaic AI, Dataiku,
> SageMaker Pipelines, Prem, Katonic, Predibase and a dozen
> others all ship visual/no-code fine-tuning of open-weights
> models. The wedge is the *closed loop around* the fine-tune:
> eval-driven curriculum, LLM-native drift, auto-promotion, and
> compliance-artifact emission — all in one product.

---

## 1. Vision & Scope

### 1.1 What we are building

A closed-loop LLMOps platform for regulated industries. The
user fine-tunes an open-weights model on their proprietary data
— that part is table stakes now — and the platform takes
ownership of keeping that model correct and compliant over time:

- Watching its outputs for quality regressions (eval-score
  decay, embedding drift, user-feedback signal).
- Retraining automatically when the signal crosses a threshold.
- Scoring the candidate against the incumbent on a versioned
  eval set, and auto-promoting when it wins (no human approver
  in the hot path, but every promotion leaves an audit trail
  and a revert button).
- Emitting a regulator-ready audit pack on every promotion
  (EU-AI-Act Article 11 Annex IV, SR 11-7, ISO 42001) as a
  signed PDF + artifact bundle.

A visual canvas, connectors, scheduling, and model exports are
all *in* the product — but they're the plumbing, not the
selling point.

### 1.2 Guardrails (non-goals for v1)

- Pre-training foundation models from scratch — we fine-tune
  open weights only.
- Closed-weights model hosting as targets for fine-tuning —
  we route to OpenAI / Anthropic / Gemini APIs for *eval
  comparisons* only; training targets open weights.
- A notebook product — the canvas + CLI are primary surfaces.
- A data-labeling tool — integrate with Label Studio / Argilla.
- A feature store — rely on Feast or plain Parquet.
- Multi-tenant cloud portal with billing in v1 — single-tenant
  cloud + enterprise on-prem.
- A standalone drift-monitoring product — drift signals are
  first-class *because* they close the retrain loop, not as a
  dashboard category.

### 1.3 Success criteria

- A team without an ML platform hire fine-tunes a 7–13 B open
  LLM on proprietary data and puts it in production inside a
  day.
- Three weeks later, new data arrives, drift fires, the
  platform retrains, beats the incumbent on the versioned
  eval set, auto-promotes, emails the owner, and drops an
  EU-AI-Act-compliant audit pack. Zero manual steps.
- The entire stack runs air-gapped on a single customer GPU
  box with zero outbound calls.
- Every artifact exports to a format that runs *without
  Crucible* (safetensors, GGUF, ONNX, pickle, joblib). No lock-in.
- The audit pack a regulator receives is accepted on the first
  review at a lighthouse customer.

---

## 2. The USP thesis

The space is crowded. The fine-tuning layer alone has 12+
serious competitors in 2026. Drift monitoring has another 9.
Eval platforms another 5. AI governance another 6. But
**nobody ships the closed loop end-to-end for LLMs**.

We win on one primitive — the **Eval → Drift → Retrain →
Promote → Audit loop**:

```
  ┌─ eval set (versioned) ──────────────────┐
  │                                         │
  ▼                                         │
 champion model                             │
  │                                         │
  ├─► scheduled / ad-hoc inference          │
  │    │                                    │
  │    └─► drift signals (embedding,        │
  │         eval-score decay, user          │
  │         feedback) ─► trigger            │
  │                         │               │
  │                         ▼               │
  │                      retrain on         │
  │                      fresh data         │
  │                         │               │
  │                         ▼               │
  │                     challenger ─► eval ─┘
  │                                  │
  │                                  ▼
  │                   wins? ─yes─► promote ─► audit pack
  │                     │
  │                     no
  │                     │
  │                     ▼
  │                  stay on champion;
  │                  notify owner;
  │                  queue human review
  │
  └─ all transitions logged, signed, revertable ─
```

Why this is defensible:

| Competitor category  | Does the loop?  | For LLMs?  | Auto-promote?  | Audit pack?  |
|---|---|---|---|---|
| Fine-tune platforms (Unsloth, LlamaFactory, H2O LLM Studio, Mosaic AI, Dataiku, SageMaker, Prem, Katonic, Predibase) | No | Yes | No | No |
| Classical MLOps with C/C (DataRobot, Snowflake, Databricks MLOps, H2O MLOps) | Partial | No | Human-approval gated | No |
| LLM drift monitoring (Arize, Langfuse, LangSmith, Confident AI, Galileo, Aporia, Evidently, Helicone) | Detect only | Yes | n/a | No |
| LLM eval (DeepEval, HoneyHive, Braintrust, MLflow eval) | Score only | Yes | n/a | No |
| AI governance overlays (Credo AI, trail, Holistic AI, EQS, AuditDraft, Swept AI) | No | Agnostic | n/a | Document-only |

*No row below us has every column checked for LLMs.* Every
customer that wants this today assembles 3–4 of these products
and writes glue. The glue is the product.

**Positioning:** *Your LLM stays in spec and in compliance,
automatically, as your data changes.*

**Buyer pain:** "We fine-tuned a Llama six months ago. It's
gotten worse and we don't know why. Re-tuning will take a
sprint and then we'll have to convince legal the new one is
safe to deploy. Our auditors are already asking questions."

**What kills the deal:**
- Customer hasn't shipped a first fine-tune yet — we're too
  heavy; send them to Unsloth first.
- Customer's use case is classical tabular ML — send them to
  DataRobot.
- Customer is happy with a single frozen model and doesn't
  care about drift or audit — we'd be overkill.

---

## 3. Competitive landscape (what I'd tell a prospect)

**"We're not the fine-tuner."** If all you need is to fine-tune
once and deploy, Unsloth, LlamaFactory, H2O LLM Studio, or
Databricks Mosaic AI will do it. They're all good. We use the
same underlying libraries (HF Transformers, PEFT, TRL,
DeepSpeed, vLLM) — that layer isn't our moat.

**"We're not the monitoring tool."** Arize, Langfuse, LangSmith,
Confident AI, Galileo, Aporia, Evidently — all solid for
production LLM observability. We use their core ideas
(embedding drift, eval-score tracking) but as *triggers*, not
as a standalone dashboard product.

**"We're not the governance overlay."** Credo AI, trail,
Holistic AI, EQS, AuditDraft, Swept AI — all legitimate AI
governance platforms. They document your process. We emit the
documentation *as a byproduct of training*, which means one
procurement instead of two and one source of truth instead of
two.

**"We're the loop."** When something connects the fine-tuner,
the monitor, the eval harness, and the auditor in one product
that auto-promotes and auto-documents — that's what gets bought.

---

## 4. ICP / target buyer

- Company size: 500–10 000 employees, $100 M–$5 B revenue.
- Industry: BFSI, healthcare/pharma, legal, government,
  defense, manufacturing IP, insurance. Anywhere an internal
  counsel has heard of EU AI Act / SR 11-7 / ISO 42001.
- Buyer title: VP Data / Head of ML / Director of AI
  Engineering, backed by General Counsel / CISO.
- Trigger event: "Our fine-tuned model's quality has drifted
  and we can't tell when"; or "Auditors asked for AI model
  documentation and we don't have it."
- Budget: $80–250 K/yr for the SaaS tier (seat + compute);
  $250–600 K/yr enterprise on-prem with SLA and audit pack
  included.
- Sales motion: founder-led → 5 design partners across 3
  verticals → vertical-specific hire.

---

## 5. Technology Stack

| Concern | Choice | Why |
|---|---|---|
| Orchestrator, API, scheduler, drift engine | **Rust** + **Axum** | Long-running workflows, single binary for on-prem, safe concurrency |
| Training workers | **Python 3.11** + **PyTorch** + **HuggingFace** (Transformers / PEFT / TRL / Accelerate) + **DeepSpeed** | Non-negotiable — this is where the ML ecosystem lives |
| Classical-ML backstop | **scikit-learn**, **XGBoost**, **LightGBM** | For customers whose data is tabular and LLM isn't the right tool |
| Workflow engine | **Temporal** | Long-running, checkpointed, retry-aware — retraining jobs are not HTTP requests |
| Job isolation | **Docker** / **Podman** (rootless for air-gap) | |
| GPU orchestration | **Kubernetes** + NVIDIA device plugin (cloud) / bare-metal pool manager (single-box on-prem) | |
| Eval harness | **MLflow-eval** (embedded) + **DeepEval**-compatible dataset format | Interoperate with the format customers already know |
| LLM-as-judge runner | Our own (runs any supported model as judge, local or remote) | Cost, latency, and audit control |
| Drift engine | Custom, LLM-native (embedding MMD, eval-score PSI, user-feedback signal); **Evidently** for classical | |
| Object store | **MinIO** (on-prem) / **S3** (cloud) | |
| Metadata DB | **PostgreSQL 16+** via **SQLx** | |
| Inference serving | **vLLM** (LLMs) / **Triton** (vision + tabular) | |
| Multi-adapter serving | **LoRAX** or built on vLLM | For multi-tenant hosting |
| Frontend | **React 18** + **TypeScript** + **Vite** + **React Flow** + **shadcn/ui** + **Tailwind** | |
| Desktop shell | **Tauri 2** | On-prem admin UI as a single binary |
| Auth | **OIDC** (Keycloak-compatible), SCIM | |
| Secrets | **Vault** (enterprise) / **age** + OS keyring (local) | |
| Signing | **sigstore / cosign** for artifacts + audit packs | |
| Observability | **tracing** + **OTel** + **Prometheus** + **Grafana** | |
| Notifications | SMTP + Slack + webhook + PagerDuty | |

All OSI-approved for the runtime. No paid runtime dependencies.

---

## 6. Design Principles

- **Close the loop.** Every feature earns its place by making
  the drift→retrain→promote→audit loop faster, safer, or more
  observable. One-off fine-tuning is a side effect.
- **Eval is the center, not the right-hand side.** The golden
  eval set is the source of truth the product organizes around
  — not a report card you look at after training.
- **Auto by default, human by exception.** Promotion is
  automatic when eval passes and the rule is met. Humans are
  called in when the rule *fails* (not to rubber-stamp
  successes).
- **Compliance is a byproduct, not a bolt-on.** Every promotion
  emits a signed audit pack. If it's not emitted, the
  promotion didn't happen.
- **No lock-in ever.** Every artifact exports to a format that
  runs without Crucible. This is load-bearing for the sale.
- **On-prem is not an afterthought.** Cloud features get built
  on top of on-prem, not the other way.
- **Python for training, Rust for system.** Clean process
  boundary.
- **Reproducibility over cleverness.** Every run pins model
  weights hash, dataset hash, code commit, hyperparameters, and
  container digest. Rerunnable in one click.
- **Fail loudly, recover gracefully.** Retraining jobs are long
  and expensive. Checkpoint aggressively, resume automatically.

---

## 7. Architecture

```
              ┌────────────────────────────────────────┐
              │     Tauri Desktop / Web App            │
              │  ┌─────────────────────────────────┐   │
              │  │  React + React Flow canvas      │◄──┼── same bundle served by Axum in web mode
              │  └──────────────┬──────────────────┘   │
              └─────────────────┼──────────────────────┘
                                │
                                ▼
   ┌────────────────────────────────────────────────────────────┐
   │                 API surface (crucible-api)                 │
   │  pipelines · eval-sets · models · drift · promotions ·     │
   │  schedules · audit-packs · alerts                          │
   └────────────────────────────────────────────────────────────┘
                                │
                                ▼
   ┌────────────────────────────────────────────────────────────┐
   │          The Loop (crucible-loop — the USP)                │
   │  drift engine · eval runner · promotion engine ·           │
   │  audit-pack generator                                      │
   └───────┬────────────────────────┬────────────┬──────────────┘
           │                        │            │
           ▼                        ▼            ▼
   ┌──────────────┐          ┌─────────────┐   ┌──────────────┐
   │ Orchestrator │          │  Workers    │   │  Registry    │
   │ (Temporal)   │          │  GPU + CPU  │   │  (MLflow +   │
   │ schedules,   │          │  Python FT  │   │   MinIO/S3)  │
   │ drift-fires  │          │  containers │   │  versions +  │
   │              │          │             │   │  lineage     │
   └──────────────┘          └──────┬──────┘   └──────────────┘
                                    │
                 ┌──────────────────┼────────────────┐
                 ▼                  ▼                ▼
          ┌────────────┐    ┌─────────────┐   ┌────────────┐
          │ Connectors │    │  Datasets   │   │ Eval sets  │
          │ (DB, S3,   │    │  (Parquet,  │   │ (Goldens,  │
          │  REST,     │    │   Arrow,    │   │  LLM-judge │
          │  ServiceNow│    │   JSONL)    │   │  rubrics)  │
          │  …)        │    └─────────────┘   └────────────┘
          └────────────┘

   ┌────────────────────────────────────────────────────────────┐
   │           Inference layer (crucible-serve)                 │
   │  vLLM / LoRAX / Triton endpoints, multi-adapter routing,   │
   │  canary, shadow, per-tenant quota                          │
   └────────────────────────────────────────────────────────────┘
```

Rust owns: API, orchestration, scheduler, **drift engine**,
**promotion engine**, **audit-pack generator**, registry
bookkeeping, signing. Python owns: every line of code that
touches torch. Boundary: gRPC over UDS (on-prem) or Temporal
SDK (cloud).

---

## 8. Domain Model

Shared crate: **`crucible-core`** — pure types, no I/O.

- `Pipeline` — `{ nodes, edges, parameters, triggers, metadata }`
- `Node`, `Edge` — same shape as Kiln we already prototyped.
- `EvalSet` — versioned collection of `Golden` (input, expected
  output or expected rubric, metadata). Lineage-linked to the
  data it was curated from.
- `Golden` — one test case. Immutable once referenced by a
  promotion.
- `Metric` — how a golden is scored: exact match, rubric,
  LLM-judge template, tool-call match, embedding similarity.
- `DriftSignal` — `{ kind: EmbeddingMMD | EvalScorePSI |
  FeedbackScore | NullRate, window, threshold, cooldown }`.
- `Trigger` — `Cron | DriftSignal | DataArrival | Manual |
  Webhook`.
- `PromotionRule` — "challenger must beat champion by Δ on
  metric X with confidence Y, and must not regress on guardrail
  metrics Z, over eval set V."
- `Promotion` — an immutable record: champion id, challenger
  id, eval-set version, metric deltas, rule applied, outcome
  (promoted / rejected / queued-for-review), audit-pack ref.
- `AuditPack` — signed bundle: model card (Article 11 Annex IV
  layout), data provenance, training config, eval results,
  promotion history, revert instructions. Exported as PDF +
  JSON + signed tarball.
- `Run` — one pipeline execution; lineage to parent runs.
- `ModelRef` — `{ base, adapter?, format }`. Format ∈
  safetensors | gguf | onnx | torchscript | pickle | joblib.

Canonical on-disk: YAML (humans edit these by hand in ML teams
more than we'd like). JSON for machine use.

---

## 9. Document Formats

Files:
- `.crucible.yaml` — pipeline
- `.eval.yaml` — eval set + metric definitions
- `.model.yaml` — model ref + promotion rule
- `.drift.yaml` — drift signals + retrain policy
- `crucible.toml` — project root

JSON Schemas published at `schemas/*.json`; UI validates on
save, engine validates before execution.

Example — the loop wired up:

```yaml
# support-triage.crucible.yaml
schemaVersion: "1.0"
id: 018f5a3c-…
name: Support ticket triage
triggers:
  - kind: cron
    cron: "0 3 * * SUN"
  - kind: driftSignal
    signal: embeddingMMD
    dataset: tickets.prod
    threshold: 0.08
    window: 7d
    cooldown: 24h
nodes:
  - id: src
    kind: source.servicenow
    config: { instance: prod, table: incidents, redactPII: true }
  - id: split
    kind: transform.split
    config: { strategy: stratified, testSize: 0.2, stratifyOn: category }
  - id: train
    kind: train.hf.causalLM
    config:
      base: meta-llama/Llama-3.1-8B-Instruct
      adapter: { kind: lora, r: 16, alpha: 32 }
      epochs: 3
  - id: eval
    kind: eval.run
    config:
      evalSet: ./eval-sets/support.eval.yaml
      judge: local  # use our own LLM, not an external API
  - id: promote
    kind: promote.decide
    config:
      rule: ./promotion-rules/support.model.yaml
      onRejected: notifyOwner
  - id: audit
    kind: audit.emit
    config: { format: [ pdf, json, signed-tar ] }
edges: [ … ]
```

```yaml
# support.eval.yaml
schemaVersion: "1.0"
id: 018f5a3c-…
goldens:
  - id: g1
    input: "My printer is offline and I need to print by 5pm"
    expected:
      category: Hardware
      urgencyWithin: [high, critical]
    metrics: [categoryExactMatch, urgencyWithinSet]
  - id: g2
    # …
metrics:
  categoryExactMatch: { kind: exactMatch, on: category }
  urgencyWithinSet:   { kind: setMembership, on: urgency }
  helpfulness:        { kind: llmJudge, rubric: ./rubrics/helpful.md, scale: 1-5 }
```

```yaml
# support.model.yaml
schemaVersion: "1.0"
promotionRule:
  mustBeatOn:
    - metric: categoryExactMatch
      delta: 0.01
      confidence: 0.95
  mustNotRegressOn:
    - metric: helpfulness
      tolerance: 0.2
  minEvalSize: 500
onWin: promote
onLose: { action: notify, channel: support-ml-owners }
```

---

## 10. Execution Model

1. **Parse + validate.** YAML → typed objects. Reject on schema
   mismatch. Every file under a project is content-addressed;
   any edit mints a new version.
2. **Resolve.** Parameters, model refs, dataset refs, eval-set
   version. Pre-fetch weights if needed.
3. **Validate topology.** DAG, port compatibility, required
   inputs present, eval set not empty, promotion rule has at
   least one must-beat metric.
4. **Schedule.** Temporal workflow with checkpointed activities.
   Drift-triggered runs carry the signal's snapshot
   (distribution stats at fire time) into the run metadata.
5. **Train.** Python worker runs the trainer, streams
   loss/grad-norm/tokens-per-sec to the UI, writes checkpoints
   to object store, registers final weights.
6. **Eval.** Challenger is scored against the versioned
   eval set. Guardrail metrics are run first — a challenger
   that regresses on a guardrail short-circuits the comparison.
7. **Promote decision.** Rule engine compares champion vs.
   challenger. On pass, alias swap is atomic (blue/green).
   On fail, `queue-for-review` with a diff.
8. **Audit-pack emit.** On any transition (promoted or
   rejected), a signed pack is written to the registry and
   linked to the promotion record.
9. **Notify.** Success ↦ low-signal email; rejection ↦
   owner + reviewer email with diff; error ↦ owner + on-call.

Preview runs (user clicks "preview at node") short-circuit at
that node with a row cap — same subgraph executor as the
Kiln design.

---

## 11. Plugin / Extensibility

Four registries:

1. **Connectors** — `DataSource` trait. Parquet, CSV, JDBC,
   REST, S3, HuggingFace Datasets, **ServiceNow, Salesforce,
   Jira, SharePoint, Zendesk, Snowflake** (the ones that make
   v1 faster to sell). Each declares a PII-redaction profile.
2. **Trainers** — `Trainer` trait (Python). HF causal-LM SFT,
   HF classification, HF DPO, Diffusers LoRA, sklearn, XGBoost,
   LightGBM. Each declares its config schema (pydantic → JSON
   Schema) for UI form generation.
3. **Evaluators + metrics** — `Metric` trait. Exact match,
   set membership, regex, embedding similarity, ROUGE / BLEU /
   BERTScore, LLM-as-judge (with rubric), tool-call match,
   code-exec correctness.
4. **Drift detectors** — `DriftSignal` trait. Embedding MMD,
   eval-score PSI, user-feedback score, null-rate, custom
   user-defined (Python UDF).

No dynamic loading in v1. Python registries are loaded via
entry-points; Rust registries via `inventory`.

---

## 12. UI Architecture

- **Shell** — menu bar, project tree, tabs, status, dockable
  panels. Reusing the Kiln shell we already know works.
- **Canvas** — React Flow. Pipeline-first view; a separate
  "loop-view" overlays the drift signals + promotion history
  on the same DAG.
- **Toolbox** — operator registry from the API.
- **Property panel** — schema-driven forms + wizards for the
  complex ones (LoRA config, eval-set builder,
  promotion-rule builder, drift-signal builder).
- **Eval workbench** — first-class view. Import goldens from
  Label Studio / CSV / production traffic capture, edit,
  version, diff versions, preview metric results. The center
  of the product.
- **Drift dashboard** — per-dataset and per-model signals
  overlayed with promotion events.
- **Model registry view** — versions, lineage, eval-score
  history, promotion history, one-click rollback.
- **Audit-pack viewer** — inline preview of the generated
  Article 11 model card; download PDF / JSON / signed tar.
- **Schedules + alerts tabs** — same as Kiln.

State: Zustand + TanStack Query. Playwright e2e;
Vitest unit.

---

## 13. Server Architecture

- **`crucible-api`** — Axum routes: pipelines, eval-sets,
  models, promotions, drift signals, schedules, alerts,
  audit-packs. SSE for live run events.
- **`crucible-loop`** — the USP surface: drift engine, eval
  runner orchestration, promotion engine, audit-pack
  generator. Pure Rust.
- **`crucible-orchestrator`** — Temporal client, worker-pool
  manager.
- **`crucible-worker-py`** — Python trainer host. One per GPU
  node.
- **`crucible-serve`** — inference gateway. vLLM / LoRAX /
  Triton backends. Canary, shadow, per-tenant routing.
- **Auth** — OIDC from day one (we sell to enterprise);
  desktop single-user mode is the PLG trial affordance.
- **Storage** — Postgres for metadata, S3/MinIO for artifacts,
  Vault for secrets, Redis for cache.

---

## 14. Phased Roadmap

Each phase ships an artifact. No phase N+1 until N is green.

### Phase 0 — Foundations (2 weeks)
- Cargo + Python workspaces, CI matrix, dual-license.
- `crucible-core` types + schemas + ts-rs + pydantic mirror.
- `crucible-testkit`.
- Minimal `crucible-cli`: `validate`, `run`.

**Deliverable:** `crucible validate examples/support.crucible.yaml` passes.

### Phase 1 — First fine-tune, CLI only (3 weeks)
- One trainer: HF causal-LM SFT with LoRA.
- One connector: CSV/JSONL.
- Safetensors export.
- Temporal runtime + GPU worker.

**Deliverable:** fine-tune a 7 B model on a toy dataset from CLI.

### Phase 2 — **Eval as a first-class citizen** (3 weeks)
- `.eval.yaml` format + JSON Schema.
- Golden-set CRUD, versioning, diff between versions.
- Metric kinds: exactMatch, setMembership, regex, embedding
  similarity, rouge/bleu/bertscore, llmJudge.
- Eval-run operator + eval report artifact.
- UI: Eval workbench (build, version, diff).

**Deliverable:** `crucible eval examples/support.eval.yaml
--model my-ft-llama` produces a versioned report. Workbench
works.

### Phase 3 — Canvas designer (4 weeks)
- Tauri + React shell (reuse Kiln shape).
- React Flow canvas, operator toolbox, schema-driven property
  panel.
- Save/open `.crucible.yaml`.
- Click-run a pipeline from the canvas.

**Deliverable:** click-build the Phase 1+2 pipelines in the UI.

### Phase 4 — Drift engine + promotion engine (4 weeks)
- `crucible-loop` crate.
- Drift signals: embeddingMMD, evalScorePSI, nullRate,
  feedbackScore. Streaming stats over a configurable window.
- `PromotionRule` evaluator: must-beat + must-not-regress
  with confidence bounds.
- Champion/challenger alias swap (blue/green).
- `.drift.yaml`, `.model.yaml` formats + schemas.

**Deliverable:** synthetic drift test — inject shifted data,
drift fires, retrain kicks off, challenger wins, promoted.
Zero human clicks.

### Phase 5 — Registry + scheduling + notifications (3 weeks)
- MLflow registry embedded; artifacts in MinIO/S3.
- Cron + drift triggers wired to Temporal.
- Email (SMTP + templating), Slack, webhook, PagerDuty.
- UI: registry view, schedules tab, alerts tab.

**Deliverable:** a nightly schedule retrains on drift, emails
the owner, rolls back on one click.

### Phase 6 — **THE USP: audit-pack generator + closed loop** (4 weeks)
- Audit pack: Article 11 Annex IV model card, data provenance,
  training config, eval results (versioned), promotion
  history, signing (cosign).
- Exports: PDF, JSON, signed tar.
- Audit-pack viewer in the UI.
- Queue-for-review flow when rule fails.
- First demo script: fine-tune → drift-fire → retrain →
  auto-promote → audit-pack-drops.

**Deliverable:** the demo above runs end-to-end. A lighthouse
customer accepts the audit pack on first review.

### Phase 7 — Online inference + multi-adapter serving (4 weeks)
- vLLM + LoRAX for multi-adapter hosting.
- Triton for non-LLM.
- Canary (%-split) and shadow (mirror) traffic.
- Per-tenant quota and cost attribution.
- Endpoint registry + latency/throughput dashboards.

**Deliverable:** host 10 fine-tuned adapters on one base
model, route by tenant id, shift 10 % to a canary.

### Phase 8 — Vertical connectors + PII redaction (3 weeks)
- ServiceNow, Salesforce, Jira, Zendesk, SharePoint,
  Snowflake connectors.
- PII detection + redaction (presidio + custom patterns);
  per-connector redaction profiles.
- Extraction + chunking + auto-eval-seed from production
  traffic.

**Deliverable:** "Connect ServiceNow → fine-tuned triage model
in an afternoon."

### Phase 9 — Hardening, on-prem bundle, v1.0 (5 weeks)
- OIDC, SCIM, RBAC (viewer / developer / approver / admin),
  immutable audit log.
- Offline installer: container images + Helm chart +
  docker-compose; SBOM, CVE scan.
- OTel + Prometheus + Grafana shipped.
- Desktop installers (MSI/DMG/AppImage) for admin UI.
- Docs site.

**Deliverable:** v1.0 RC. Air-gapped install at a lighthouse
customer, in production.

### Beyond v1
- Eval-driven curriculum (eval failures auto-generate synthetic
  training data).
- RAG-as-operator inside the pipeline.
- Inline LLM-as-judge ensembles.
- Federated fine-tuning (BFSI multi-subsidiary).
- Vertical packs: Crucible for Healthcare / BFSI / Legal
  (preloaded compliance defaults, eval rubrics, connectors).
- Migration importers from SageMaker / Vertex / Mosaic.

---

## 15. Testing Strategy

| Level | Tool | What |
|---|---|---|
| Rust unit | `cargo test` | Core types, validation, drift math, promotion rule evaluator |
| Python unit | `pytest` | Trainers, metrics, judges |
| Property | `proptest` / `hypothesis` | Document round-trip, eval-set versioning |
| Golden | fixture pipeline + expected eval-score hash + expected audit-pack contents | End-to-end |
| GPU smoke | nightly on a small GPU runner | Real LoRA + vLLM sanity |
| Bench | `criterion` + `pytest-benchmark` | Drift-compute hot path, eval throughput |
| UI unit | `vitest` | Stores, components |
| UI e2e | `playwright` | Build pipeline → train → eval → promote → rollback → download audit pack |

Every golden test pins model weights hash, tokenizer hash,
metric output (with tolerance), and audit-pack structural
equality. No nondeterminism without a seed + tolerance.

---

## 16. Observability

- `tracing` (Rust) + `structlog` (Python), JSON in prod.
- Spans per run: `run.id`, `pipeline.id`, `model.base`,
  `adapter.kind`, `gpu.count`, `dataset.hash`, `eval_set.version`.
- Prometheus: `crucible_run_total`, `crucible_run_duration`,
  `crucible_gpu_util`, `crucible_tokens_per_second`,
  `crucible_drift_score{signal,dataset}`,
  `crucible_promotions_total{outcome}`,
  `crucible_audit_packs_emitted_total`.
- OTel OTLP behind a feature flag.
- Event bus: `RunQueued`, `RunStarted`, `CheckpointWritten`,
  `EvalCompleted`, `DriftTripped`, `ChallengerScored`,
  `PromotionDecided`, `AuditPackEmitted`, `Rollback`.

---

## 17. Security & Compliance

Load-bearing for the sale. Non-negotiable:

- No outbound calls without explicit opt-in. Air-gap is a first-
  class deployment mode.
- Secrets encrypted at rest; keys from Vault / OS keyring.
- Every artifact signed (cosign); registry verifies before
  serving.
- Every promotion event on an append-only audit table with a
  hash-chain seal.
- RBAC: viewer / developer / approver / admin.
- Data residency: per-project bucket + KMS key.
- Prebuilt policy packs: EU AI Act (Article 11 / High-risk
  classification), SR 11-7, ISO 42001, NIST AI RMF.
- Audit-pack generator (§6 Phase 6) produces a document
  auditors accept. Key test: a lighthouse customer's auditor
  accepts the pack on first review without a supplemental
  request.

---

## 18. Go-to-Market

**Distribution**
- Desktop trial (single-user, single-GPU) → PLG funnel.
- Cloud tier for teams (managed): $79/seat + metered GPU;
  30-day trial.
- On-prem / air-gapped: $250–600 K/yr, annual term, SLA,
  includes the audit pack's regulatory update cadence.

**Sales motion**
- Founder-led for the first 5. Target 2 BFSI, 2 healthcare, 1
  government.
- Design-partner program: discounted annual + direct engineering
  line in exchange for case studies + quarterly roadmap input.
- Hire vertical AE + SE pairs once the audit-pack demo
  converts reliably.

**Content**
- Demo video: *"Llama fine-tuned yesterday drifts today —
  Crucible retrains, promotes, and hands the auditor a PDF."*
- Blog: "Why 'retrain every Tuesday' is malpractice";
  "The audit pack your regulator actually wants";
  "Closing the eval-drift-retrain loop for LLMs".
- Conferences: MLOps World, Ray Summit, Data Council,
  ISACA / IAPP (for compliance buyers).
- Open-source the connectors + the drift library + the metric
  library. Keep the loop, promotion engine, audit-pack
  generator, and UI proprietary.

**Pricing anchor**
- Replaces N procurements: fine-tuner ($30–80 K) + monitor
  ($40–80 K) + eval platform ($20–40 K) + governance overlay
  ($50–150 K). We bundle at 40–60 % of summed-vendor quotes.

---

## 19. Open Questions

1. **Temporal vs Ray.** Temporal for orchestration + Ray for
   distributed training inside a worker is the likely answer.
   Revisit Phase 1.
2. **MLflow vs custom registry.** MLflow's data model is fine;
   its UI is dated. Self-hosted MLflow under a custom UI is
   probably right; consider forking the tracking server long-
   term.
3. **Subprocess vs pyo3.** Start with subprocess; revisit if
   cold-start becomes a hot complaint.
4. **Multi-tenant cloud.** Phase 9+ only if pull is strong.
5. **TensorFlow?** Skip unless a lighthouse customer demands it.
6. **LLM-as-judge consistency.** Judges drift too. Do we
   pin a judge model version per eval set? (Probably yes.)
7. **Vertical pack timing.** Do we launch horizontal and
   add vertical packs in Phase 10, or lead with one vertical
   from day one?

---

## 20. How we work together

- Phases in order; each phase ships.
- Non-trivial changes go through PR-style diffs reviewed before
  merging.
- Architectural changes update this document in the same
  commit as the code.
- Design-principle exceptions (§6) are noted in-code with a
  `// PRAGMA:` comment + link to discussion.

**Current status.**

Phase 0 green, plus the three CPU-runnable USP-carrying slices —
Phase 2 eval types, Phase 4 promotion-rule evaluator + drift math
kernel, Phase 6 audit-pack format + signing — landed early,
followed by Phase 1 scaffolding (gRPC contract + Python trainer
skeleton + Rust tonic client), and the first orchestrator slice
(`crucible-loop::execute_loop` stitching drift → train → eval →
promote → audit with production-discipline invariants enforced).
The "no phase N+1 until N is green" discipline (§14) is being
*consciously relaxed* for these slices; call-out per §20 is
preserved here.

*Phase 0 shipped:*
- Cargo workspace + dual MIT/Apache license + pinned stable
  toolchain.
- `crucible-core` with `Pipeline`, `Node`, `Edge`, `Parameter`,
  `PortRef`, `Position`, `Trigger` (Cron / DriftSignal / Manual
  / Webhook). Graph-level validator rejects bad schema version,
  duplicate ids, dangling edges, empty pipelines, cycles.
- `crucible-cli` with `validate`, `eval-validate`, `schema`
  (emits JSON Schema), `run` (Phase-1 stub).
- `crucible-testkit` — fixture loaders keyed off
  `CARGO_MANIFEST_DIR` so every crate's tests agree on
  `examples/`.
- `examples/support.crucible.yaml` — 6-node pipeline with both
  a cron and a driftSignal trigger.
- `.github/workflows/ci.yml` — fmt + clippy (-D warnings) +
  build + test on Ubuntu / macOS / Windows, smoke-tests both
  CLI `validate` commands, and regenerates + diffs the JSON
  Schemas (CI fails if they desync from the Rust types).

*Phase 2 slice landed:*
- `crucible-core::eval` with `EvalSet`, `Golden`, `Metric`
  (enum over ExactMatch / SetMembership / Regex /
  EmbeddingSimilarity / LlmJudge / Rouge / Bleu / BertScore /
  ToolCallMatch). Eval-set validator rejects bad schema
  version, empty eval sets, duplicate golden ids, unknown
  metric refs.
- `examples/support.eval.yaml` — 5 goldens + 3 metrics,
  including an LLM-judge guardrail.
- `schemas/crucible-pipeline-1.0.json` and
  `schemas/crucible-eval-1.0.json` — generated from the Rust
  types via `schemars`; CI enforces they stay in sync.

*Phase 4 slice landed — promotion-rule evaluator:*
- `crucible-core::promotion` with `PromotionRule`, `MustBeat`,
  `MustNotRegress`, `Action` (tagged enum — Promote /
  Reject / QueueForReview / Notify), `ScoreMatrix`,
  `PromotionDecision` (Promote / Reject / NeedsReview, each
  carrying structured `Reason` records), and
  `CheckKind` / `CheckOutcome` for the audit trail.
- `decide()` — paired-bootstrap CI (deterministic SplitMix64,
  fixed seed, 10 000 resamples) for must-beat checks; point
  comparison on the mean for must-not-regress guardrails. Hard
  failure folds to Reject, insufficient-data folds to
  NeedsReview, and a hard failure alongside insufficient data
  still Rejects — evidence of regression beats absence of
  evidence elsewhere.
- Validator rejects bad schema version, empty `mustBeatOn`,
  duplicate metric ids per list, negative delta / tolerance,
  confidence outside (0, 1), and `minEvalSize == 0`.
- `crucible-cli` gains `promote-check <rule> <champion> <challenger>`
  with exit codes 0 (Promote) / 2 (Reject) / 3 (NeedsReview) — shell
  callers and the orchestrator can branch on the code alone.
- `schemas/crucible-promotion-1.0.json` — generated via
  `schemars`; CI regen-and-diff extended to cover it.
- `examples/support.model.yaml` + matching
  `support.champion-scores.json` / `support.challenger-scores.json`
  fixtures (20 paired goldens, designed to Promote); CI smoke-tests
  `promote-check` against them.

*Phase 4 slice landed — drift math kernel + engine:*
- `crucible-core::drift` with `DriftDoc`, `DriftSignal`, `DriftKind`
  (enum: EmbeddingMmd / EvalScorePsi / NullRate), `SignalSamples`
  (tagged enum: EmbeddingVectors / Scalars / NullCounts),
  `DriftSamples`, `DriftReport` / `DriftScore` / `TripOutcome`,
  plus the three math primitives as pure functions: `mmd_rbf`
  (unbiased V-statistic, RBF kernel, median-heuristic bandwidth),
  `psi` (equal-width bins over the reference range, ε-smoothing),
  `null_rate`.
- `evaluate()` runs every declared signal, folds hard trips over
  insufficient-data (same conservative fold as the promotion
  evaluator — evidence of drift beats absence of evidence).
- Document validator rejects bad schemaVersion, empty signals,
  duplicate ids, negative thresholds, PSI bins < 2, and
  non-positive / non-finite bandwidth.
- `crucible-cli` gains `drift-check <spec> <reference> <current>`
  with exit codes 0 (no trip) / 2 (any trip) / 3 (insufficient
  without trip).
- `schemas/crucible-drift-1.0.json` — generated via `schemars`;
  CI regen-and-diff extended to cover it.
- `examples/support.drift.yaml` + matching
  `support.drift-reference.json` / `support.drift-current.json`
  fixtures (8 vectors / 24 scalars / null counts — designed to
  report ok); CI smoke-tests `drift-check` against them.
- `feedbackScore` named in PLAN.md §14 Phase 4 is deliberately
  deferred — it's a stream aggregate, not a distribution-distance
  kernel, and belongs in `crucible-loop`. Module docs say so.

*Phase 6 slice landed — audit-pack format + ed25519 signing:*
- `crucible-core::audit` with `AuditPack` (schemaVersion, packId,
  createdAt, modelRef, evalSetRef, promotionDecision,
  optional driftTrigger, extensions slot), `ModelRef`, `EvalSetRef`,
  `AuditSignature` envelope (algorithm / publicKey / digest /
  signature, sigstore-simple-signing-shaped), and typed errors
  (`AuditError`, `AuditValidationError`).
- `to_canonical_json` — BTreeMap-backed, ryu-deterministic float
  formatting, byte-reproducible across runs for the same inputs
  (verified by CI re-emit-and-diff).
- SHA-256 digest as `sha256:<hex>` (cosign-compatible string form).
- `sign()` + `verify()` using ed25519-dalek; RFC-8032 deterministic
  signatures so two signings over the same content match bit-for-bit.
- Digest check runs before crypto check on verify, so tampered
  content gets a specific `DigestMismatch` error rather than a
  generic `BadSignature`.
- `crucible-cli` gains `audit emit` (promotion + optional drift +
  context + signing-key → canonical pack + detached `.sig`) and
  `audit verify` (pack + sig + verifying-key → exit 0 / 2).
- `schemas/crucible-audit-1.0.json` — generated via `schemars`;
  CI regen-and-diff extended to cover it.
- Demo keypair committed under `examples/audit-signing.key` +
  `examples/audit-verifying.key` (derived from a known seed;
  **not for production** — a test helper pins them so drift is
  caught immediately). `examples/support.audit-context.json` +
  `support.promotion-decision.json` + `support.drift-report.json`
  drive a full emit→verify smoke path; the resulting
  `support.audit-pack.json` and `.sig` are committed.
- CI runs: (a) verify the committed pack (catches signature drift),
  and (b) re-emit the pack and `diff` against committed (catches
  byte-reproducibility regressions — toolchain changes, map
  ordering, float formatting).
- Scope cuts flagged in module docs: PDF rendering, tar bundling,
  cosign OCI envelope wrapping (same primitives, outer wrapper
  only), and content expansion (data provenance, training config,
  promotion history, revert instructions) — those need layers
  that don't exist yet; `extensions: BTreeMap<String, Value>` is
  the designated slot so they land without a schema-version bump.

Verified: 75/75 tests (17 audit + 25 drift + 16 promotion + 16 prior +
1 extra audit test pinning the committed fixture keys to the seed),
`cargo clippy -D warnings` clean, `cargo fmt --check` clean.
`validate`, `eval-validate`, `promote-check`, `drift-check`,
`audit emit`, `audit verify` all succeed on the shipped examples.
Safety-critical tests cover signature tampering, content tampering,
wrong algorithm, wrong key length.

*Phase 1 scaffolding landed — gRPC contract + Python trainer skeleton:*
- `proto/crucible-trainer-v1.proto` — authoritative Rust↔Python
  wire contract. `service Trainer` with `HealthCheck` (version +
  capabilities) and `StartTraining` (streaming `TrainingProgress`
  over Init / Step / Checkpoint / Completion / Failure variants via
  a `oneof phase`). Wire-level forward-compat rules documented
  inline.
- `workers/trainer/` — Python 3.11 package `crucible_trainer` with
  `TrainerServicer` implementing the contract against a **CPU
  dry-run** backend: HealthCheck honestly advertises only
  `cpu-dry-run`, StartTraining emits a scripted Init → 5×Step →
  Checkpoint → Completion sequence with deterministic SHA-256
  digests (same byte-reproducibility invariant the audit pack
  relies on). `python -m crucible_trainer --bind …` runs the
  server; `scripts/generate_stubs.py` regenerates gRPC stubs from
  the proto (gitignored, regenerated on CI every run — proto is
  single source of truth).
- Generated stubs normalized for sub-package imports (patching
  grpcio-tools' default flat `import foo_pb2` → `from . import
  foo_pb2 as …`).
- 9 pytest tests exercising the full RPC surface in-process:
  HealthCheck shape + capability honesty (no overclaims),
  StartTraining event sequence / run-id echoing / total-step
  reporting / loss-monotonicity / digest determinism + run-id
  sensitivity, and server-close propagation as `grpc.RpcError`.
- CI: new `python-trainer` job on ubuntu-latest — setup-python 3.11,
  pip-cached dev deps, stub regen, editable install, pytest.
- Deliberately deferred: Rust-side proto compilation (lands when
  the first orchestrator client consumes the service — tonic +
  prost-build footprint isn't worth dragging in before there's a
  caller). Real training deps (torch / transformers / peft /
  accelerate / trl / deepspeed / vllm) land with the GPU-backed
  worker slice.

Verified: 9/9 Python tests pass locally in ~0.6s; 75/75 Rust tests
still green; clippy / fmt still clean.

*Phase 1 scaffolding — Rust-side tonic client closed the Rust↔Python loop:*
- New crate `crates/crucible-worker-client/` — tonic-compiled
  client + server stubs from `proto/crucible-trainer-v1.proto`.
  `TrainerClient` is a thin async wrapper with `connect`,
  `health_check`, and streaming `start_training` — re-exports the
  generated message types so callers don't need the `proto::`
  module path. Server stubs are only used by the in-crate tests.
- Protoc comes from `protoc-bin-vendored` as a build-dep — dev
  machines and CI don't need a system protoc install. `build.rs`
  points `PROTOC` at the vendored binary and calls
  `tonic_build::compile_protos`.
- 2 Rust-native unit tests spin a tonic-in-Rust `MockTrainer`
  server in-process (no Python dep) and drive the client against
  it: `HealthCheck` round-trip, `StartTraining` stream shape
  (Init + N×Step + Completion, run_id echoed on every event).
  These catch proto-generation regressions without cross-language
  plumbing.
- 2 `#[ignore]`-gated cross-language tests in
  `tests/cross_language.rs` read `CRUCIBLE_TRAINER_ADDR` and
  exercise the same assertions against the live Python worker.
  Mirror the pytest suite so proto drift between the two
  regenerations fails loud.
- CLI gains `trainer health --addr <host:port>` — wraps the async
  client in a local `current_thread` tokio runtime, prints
  version + capabilities, exits 0 on healthy / 1 on connect
  failure. Bare `host:port` is auto-prefixed with `http://`.
- CI: new `cross-lang` job on ubuntu-latest installs both
  toolchains, starts the Python worker in the background, waits
  for the port to bind, runs `cargo test --test cross_language
  -- --ignored`, tears down the worker. The vendored protoc keeps
  the rust job unchanged.

Verified locally: 79 Rust tests (75 core + 2 worker-client unit +
2 cross-lang against a live Python worker), 9 Python tests, clippy
`-D warnings` clean, `cargo fmt --check` clean. `crucible trainer
health --addr 127.0.0.1:50051` against a running worker returns
`ok  0.1.0-cpu-stub  (cpu-dry-run)` and exit 0.

*Orchestrator slice landed — the `crucible-loop` crate stitches every shipped slice into one pipeline:*
- New crate `crates/crucible-loop/` with `execute_loop(config,
  trainer, evaluator) -> Result<LoopOutcome, LoopError>`. Phases:
  drift → train → eval → promote → audit → signed pack. The trigger
  (`LoopTrigger::Drift { doc, ref, cur }` | `Scheduled` | `Manual`)
  decides whether drift is evaluated or skipped.
- Driver abstraction — `TrainingDriver` / `EvalDriver` async traits
  (object-safe via `async-trait`) obscure whether the trainer is a
  gRPC client, a CPU stub, or a managed service. Tests drive the
  loop with fixed-response mocks — no network, no filesystem, no
  child process.
- Outcome enum carries the full story for the auditor: every
  Promoted / Rejected / NeedsReview outcome includes the decision,
  the signed audit pack, and the signature envelope. The two failure
  outcomes (TrainingFailed, EvalFailed) carry the drift report and
  the partial artifact so a human can inspect what happened.
- Production-discipline invariants enforced by construction:
  (a) determinism — no `SystemTime::now()`, no thread-local RNG, no
  `HashMap` iteration anywhere on the loop path; `created_at` and
  `pack_id` are caller-supplied inputs; (b) typed errors — `LoopError`
  enumerates every pre-execution failure with `#[from]` source
  chaining to the underlying crate errors; (c) no hidden I/O — the
  orchestrator does zero file / network I/O itself, all behind the
  driver traits; (d) structured observability — every phase enters a
  `tracing` span with `run_id` and duration; callers pick the
  subscriber; (e) conservative fold — hard failure beats insufficient
  data, same rule as `promotion::decide`.
- 8 unit tests cover every outcome variant (no-drift, promoted,
  rejected, needs-review-via-guardrail, training-failed,
  eval-failed, scheduled-skip, manual-skip) plus the
  byte-reproducibility invariant (two identical runs → identical
  canonical pack bytes → identical ed25519 signatures). The
  "bad-rule-fails-fast" test uses a panicking training driver to
  prove the loop validates up-front rather than wasting training
  compute on a mis-authored rule.
- `TrainerClient` in `crucible-worker-client` gained `tracing`
  instrumentation on `connect` / `health_check` / `start_training`
  so the loop's run_id flows through the Rust↔Python boundary
  without manual threading. `async-trait` + `tracing` +
  `tracing-subscriber` added to the workspace deps.

*Loop-run CLI slice landed — the full pipeline is one command:*
- `crucible-loop` gained `drivers::fixed` module: `FixedTrainer` +
  `FixedEvaluator` — async-trait impls that return pre-computed
  `TrainedModel` / `ScoreMatrix` values. Deterministic, no I/O,
  re-invokable for retry idempotency. 3 unit tests cover ok/err/
  re-invoke paths.
- `crucible-cli` gained `loop run --config <loop.yaml>` verb. The
  YAML bundles every input (runId, packId, createdAt, model/eval
  refs, trigger {drift | scheduled | manual}, rule path, champion
  scores path, trainer config {fixed}, evaluator config {fixed},
  signing-key path, out path). Paths resolve relative to the
  config-file's parent so the example set stays relocatable.
  `deny_unknown_fields` + explicit `schemaVersion` check catch
  authoring typos at parse time.
- Exit codes: 0 Promoted / NoDrift, 2 Rejected, 3 NeedsReview,
  4 TrainingFailed, 5 EvalFailed. Lets cron / shell wrappers
  branch on operational-vs-decision outcomes without parsing stdout.
- `examples/support.loop.yaml` wires the committed fixtures into
  a scheduled-trigger demo that runs end-to-end on CPU, producing
  `support.loop-audit-pack.json` + `.sig` (committed). Swap the
  trigger to `drift` with the existing sample files to exercise
  the drift-check phase; swap to `manual` to model a human-fired
  run.
- CI gained two smoke steps: (a) `loop run` then `audit verify`
  the emitted pack — end-to-end signature proof through the CLI;
  (b) re-run, diff against the committed artifacts — enforces
  byte-reproducibility at the CLI surface (the library-level
  invariant was already covered by `crucible-loop`'s unit tests).
  The rust job gained a job-level `defaults.run.shell: bash` so
  these Unix-syntax smoke steps run portably on the windows
  runner (GH Actions ships git bash everywhere). Catches the
  pre-existing audit-emit byte-repro step too, which was
  Unix-shaped and would have flaked on Windows.
- `examples/README.md` refreshed to index the loop-related
  fixtures and document the full CLI recipe.

Verified locally: 88 Rust tests (75 core + 11 loop + 2 worker-client
unit), 9 Python tests, 2 cross-lang tests (vs live Python worker),
clippy `-D warnings` clean, `cargo fmt --check` clean. `loop run`
against `examples/support.loop.yaml` prints
`[018f5a3c-…-b000-000000000000] promoted — trained sha256:dry-run-… |
pack examples/support.loop-audit-pack.json (940 bytes) + …sig`
and exits 0; two consecutive runs are byte-identical; `audit verify`
validates the signature against the committed verifying key.

*Real eval-operator execution slice landed — local evaluator + LocalEvalDriver:*
- New crate `crates/crucible-evaluator/` with operator
  implementations + a `LocalEvalDriver` that plugs into
  `crucible_loop::EvalDriver`. Closes the "callers hand in
  pre-computed scores" gap for the four CPU-runnable metric
  variants:
  - `ExactMatch` — string equality on a named field, optional
    case-insensitive compare.
  - `SetMembership` — value at `on` must be in the legal-set
    array at `expected[on]`.
  - `Regex` — value at `on` matches the pre-compiled regex (regex
    compiled at driver-construction time so per-golden cost stays
    flat).
  - `ToolCallMatch` — array-of-tool-calls comparison by name,
    optional `match_args` adds args equality (structural JSON
    `PartialEq`).
- Operators that need infrastructure we don't ship yet
  (`EmbeddingSimilarity`, `LlmJudge`, `Rouge`, `Bleu`, `BertScore`)
  bind cleanly but **fail closed** at execute time with
  `EvalOpError::Unimplemented`. Driver bubbles that up as an
  `EvalDriverError` so the loop returns `EvalFailed` rather than
  silently scoring 0.0/1.0 on a guarded metric.
- `LocalEvalDriver::new(eval_set, candidate_outputs)` eagerly
  binds every metric in the set's catalog so regex compile errors
  surface at construction, not mid-run.
- 18 unit tests cover all four shipped operators (hits, misses,
  case-insensitive, missing-field, wrong-type, regex-bind-error,
  tool-call sequence/length/args), the unimplemented-fail-closed
  path for all five deferred variants, the
  no-candidate-for-referenced-golden error, and the empty-metrics
  → score-against-all default behaviour.
- `crucible-cli` `loop run` config gained `evaluator.kind: local`
  with `evalSet` + `candidateOutputs` paths. The Box-dyn dispatch
  in `build_evaluator` lets new evaluator variants slot in without
  touching `execute_loop`. Regex shipped as a workspace dep.
- New fixture set for the local-eval demo:
  `support.local-eval.yaml` (5 goldens, only ship-able metrics),
  `support.local-candidate-outputs.json` (per-golden outputs that
  match expected),
  `support.local-model.yaml` (rule scoped to categoryExactMatch,
  no LlmJudge guardrail until that driver lands),
  `support.local-champion-scores.json` (5 paired scores), and
  `support.loop-local.yaml` (loop config wiring it together).
- Committed signed pack from the local-eval flow:
  `support.loop-local-audit-pack.json` + `.sig`. CI runs the
  flow end-to-end, audit-verifies the pack, and re-runs to diff
  for byte-reproducibility.

Verified locally: 106 Rust tests (75 core + 18 evaluator + 11 loop +
2 worker-client unit), 9 Python tests, 2 cross-lang tests, clippy
`-D warnings` clean, `cargo fmt --check` clean. The local-eval
`loop run` against `examples/support.loop-local.yaml` prints
`[018f5a3c-…-b001-000000000000] promoted — trained sha256:dry-run-… |
pack examples/support.loop-local-audit-pack.json (719 bytes) + …sig`
and exits 0; two consecutive runs are byte-identical;
signature verifies against the committed verifying key.

*Streaming drift slice landed — sliding windows, cooldown, feedbackScore:*
- New module `crucible_core::drift::streaming` with
  `StreamingDriftEngine`. Per-signal `SignalWindow` (VecDeque-backed
  observation history + fixed reference + window spec). `observe()`
  is O(1); `evaluate(now_ns)` trims expired observations, runs the
  parent module's math kernels, folds in cooldown.
- `WindowSpec` supports two flavours: `SampleCount { max_n }`
  (eviction is order-only) and `Duration { max_ns }` (time-evicted
  at evaluate). Human-friendly parser accepts `"7d"` / `"24h"` /
  `"30m"` / `"45s"` for durations + `"1000n"` for sample counts.
  Caller-supplied epoch nanoseconds for time — engine never reads
  the system clock, same byte-reproducibility discipline as the
  audit pack.
- Per-signal cooldown: parsed from the existing `cooldown` field
  (`"24h"`) at engine construction. `StreamingScore` carries
  `fired: bool` (true iff Tripped AND not in cooldown) plus
  `cooldown_remaining_ns: Option<i64>` for observability — auditors
  see "would have fired but cooldown'd for another 12h".
- `Observation` enum: `Embedding { vector }`, `Scalar { value }`,
  `NullBucket { non_null, null }`, `FeedbackBucket { positive,
  negative }`. Kind-checked against the signal's `DriftKind` at
  observe and at construction (typed `ObservationKindMismatch` /
  `ReferenceKindMismatch` errors, no silent wrong-data).
- Engine is `Serialize` + `Deserialize` so the orchestrator can
  snapshot it for crash recovery (round-trip tested).
  `set_reference()` lets the caller pin a new champion's window as
  the reference after a successful promotion. `reset_cooldowns()`
  clears trip-time state for clean restarts.
- Closes the `feedbackScore` deferral from the earlier drift slice.
  New `DriftKind::FeedbackScore` + `SignalSamples::FeedbackCounts`.
  Math kernel returns `reference_mean − current_mean` so threshold
  remains an upper bound — the polarity inversion is hidden in the
  kernel rather than exposed via a direction enum, preserving the
  "trip when value > threshold" invariant the engine relies on.
- 17 streaming tests + 3 feedbackScore math tests cover: window
  parsing (durations, sample counts, error forms), sample-count
  eviction on observe, time eviction on evaluate, null-rate jump
  trips → cooldown suppresses → cooldown elapses → fires again,
  feedback drop trips, feedback steady doesn't, feedback
  improvement returns negative value (no trip), kind mismatch
  typed errors, missing reference / window-spec / bad cooldown
  string at construction, engine JSON round-trip.
- `schemas/crucible-drift-1.0.json` regenerated to include the
  FeedbackScore variant + FeedbackCounts samples.

Verified locally: 126 Rust tests (95 core — was 75; +20 streaming
+ feedback — + 18 evaluator + 11 loop + 2 worker-client unit), 9
Python tests, 2 cross-lang tests, clippy `-D warnings` clean,
`cargo fmt --check` clean. The two `loop run` smokes (fixed +
local evaluators) still produce byte-identical packs.

*Audit-pack content-expansion slice landed — Article 11 Annex IV typed slots:*
- `AuditPack` gained four typed-content fields, each `Option<...>`
  / `Vec<...>` with `skip_serializing_if`, so existing committed
  minimal packs serialize byte-identically to a fresh emit (proven
  by the new `minimal_pack_serializes_without_new_fields` test +
  the audit-emit byte-repro CI smoke continuing to pass without
  changing committed bytes).
- New types in `crucible_core::audit`:
  - `DataProvenance { datasets: Vec<DatasetRef> }` — Article 11
    Annex IV "data and data governance". Per-dataset `id` /
    `version` / `content_digest` (sha256 prefix-validated) /
    `sample_count` / `redacted_fields` / `consent_basis` /
    `captured_at`.
  - `TrainingConfig` — collapses `TrainingRequest` + `Completion`
    into the deterministic record: run id, base model (resolved),
    `AdapterSpec { kind, r, alpha }`, epochs, batch size,
    `seed_material`, total steps actually run, `model_digest`
    (sha256-prefixed), `model_uri`.
  - `PromotionRecord` — pack id, created_at, decision (string,
    one of `"promote" | "reject" | "needsReview"`),
    model_digest, optional `parent_pack_id`. `promotion_history`
    is a newest-last `Vec`, walkable to chain root.
  - `RevertInstructions` — previous champion pack id +
    model URI + digest, `alias_swap_command` (the actual shell /
    registry call), optional notes.
- `validate()` extended with typed checks: empty
  `dataProvenance.datasets`, empty required dataset / training-
  config / revert-instructions fields, malformed `sha256:` digest
  prefix on `content_digest` and `model_digest`, non-canonical
  `decision` value in `promotion_history`. 11 new typed-content
  unit tests; 28 audit tests total (was 17).
- Re-exports: `DataProvenance`, `DatasetRef`, `TrainingConfig`,
  `AdapterSpec`, `PromotionRecord`, `RevertInstructions` all
  surface from `crucible_core`.
- `audit emit` CLI's `AuditContext` accepts the new optional
  fields (`#[serde(default)]` on each — minimal context still
  parses and round-trips byte-identically). `deny_unknown_fields`
  added so typos in the rich-context JSON fail loud.
- New fixture `examples/support.audit-context-rich.json` — the
  reference for what an Article 11 Annex IV pack contains
  end-to-end. Two datasets with consent basis + redactions,
  realistic training config, two-deep promotion history,
  revert instructions with concrete alias-swap command.
- Committed `examples/support.audit-pack-rich.json` (3511 bytes)
  + `.sig`. CI does emit + verify + diff for byte-repro
  independent of the minimal-pack smoke.
- `crucible-loop`'s `emit_pack` constructs the new fields as
  empty / None — the loop-emitted pack stays minimal because the
  orchestrator can't yet vouch for provenance / training-config
  content (those need a dataset registry + training-worker
  capture). When those layers ship, the loop populates the slots
  without changing the wire format.
- Schema regenerated; CI guards it.

Verified locally: 136 Rust tests (105 core + 18 evaluator + 11
loop + 2 worker-client unit), 9 Python tests, 2 cross-lang tests,
clippy `-D warnings` clean, `cargo fmt --check` clean. Both the
minimal `support.audit-pack.json` and the rich
`support.audit-pack-rich.json` re-emit byte-identically. All four
loop-run smoke paths (fixed evaluator scheduled / fixed evaluator
drift not-tripped / local evaluator scheduled / local evaluator
verify) still produce byte-identical packs.

*Registry slice landed — `crucible-registry` + lineage-aware `loop run`:*
- New crate `crates/crucible-registry/` with `FileRegistry`. Layout
  is `<root>/packs/<id>.json` + `<id>.json.sig` + `<root>/champions/
  <project>.txt`. Atomic writes via tmp+rename+`sync_data` so a
  torn write across a crash never leaves a half-written file —
  load-bearing for the champion-alias swap.
- `put_pack` is **idempotent on bytes**: re-putting the same id
  with byte-identical content is a no-op; conflicting bytes raise
  `RegistryError::Conflict { existing_digest, new_digest }`. Crash
  recovery just re-puts and the registry confirms the prior write
  succeeded.
- Filename safety: `pack_id` and `project` rejected at the API
  boundary if they contain `/`, `\`, `..`, or aren't a sane
  `[A-Za-z0-9._-]+`. `RegistryError::UnsafePackId` /
  `UnsafeProjectName` typed.
- `prepare_lineage(prev_pack, project)` builds the
  `promotion_history` + `revert_instructions` for the new pack
  from the previous champion — pure function, no I/O. Returns
  `Vec<PromotionRecord>` (newest-last, chained via parent_pack_id)
  + optional `RevertInstructions` (only when prev carries a
  `training_config` with model URI + digest).
- 15 registry tests cover round-trip, idempotency, conflict
  detection, sorted listing, champion swap, unsafe id rejection,
  decision-label mapping (promote/reject/needsReview), three-deep
  lineage chain through put → swap → fetch, and corrupt-pack
  surface.
- `PromotionRecord.model_digest` changed from `String` to
  `Option<String>` — surfaces the honest "we don't know yet" case
  for predecessors that lacked a `training_config`. Validation
  accepts None; Some must be `sha256:`-prefixed (new
  `BadPromotionHistoryDigest` error). Existing minimal +
  rich audit packs continue to byte-repro because Some(digest)
  serializes identically to the old String form.
- `LoopConfig` extended with the four typed pack fields
  (data_provenance / training_config / promotion_history /
  revert_instructions). Loop core stays pure — no I/O. CLI
  `loop run` accepts an optional `registry: { path, project }`
  block; when present, it reads the previous champion before
  `execute_loop`, calls `prepare_lineage` to populate
  LoopConfig's typed fields, then on a Promote outcome puts the
  new pack and swaps the champion alias (atomic). Missing-pack
  on a champion alias is a fail-closed `bail!` — the orchestrator
  can't emit a pack with broken lineage.
- New fixture `examples/support.loop-registry.yaml` exercises the
  registry path end-to-end. First run on a clean registry produces
  a pack with empty history; a second run with a bumped pack id
  produces a pack carrying a 1-entry `promotionHistory` referencing
  the v1 pack. `examples/support-registry/` is gitignored runtime
  state; `support.loop-registry-audit-pack.json` + `.sig` is the
  committed first-run snapshot CI re-emits and diffs.
- CI smoke: clean → first run → byte-diff committed snapshot →
  second run with bumped id → assert champion alias updated →
  inspect v2 pack to confirm `promotionHistory` length 1 +
  decision = `"promote"`. Catches lineage-flow regressions.

Verified locally: 151 Rust tests (105 core + 18 evaluator + 11
loop + 15 registry + 2 worker-client unit), 9 Python tests, 2
cross-lang tests, clippy `-D warnings` clean, `cargo fmt --check`
clean. End-to-end: a clean-registry first run promotes and registers;
a second run reads v1 as previous champion, populates lineage,
emits a pack carrying the chain, persists v2, and swaps the
champion alias to v2.

*UI slice landed (first session of multi-session Phase 3 arc) —
Crucible Studio audit-pack viewer:*
- New app `apps/ui/` — Tauri 2 + Vite + React + TypeScript shell.
  Lives outside the Cargo workspace on purpose (Tauri's `gen/` +
  release artifacts are heavy; mixing with `crates/` build cache
  balloons the tree). Rust-side path-deps `crucible-core` so
  pack deserialization uses the canonical types, no duplicate
  validation logic.
- Two `#[tauri::command]` IPC handlers: `read_audit_pack(path)`
  reads + `serde_json` parses + `crucible_core::audit::validate`s
  a pack; `read_signature(path)` pulls the `<path>.sig` sidecar
  if present. Both return typed `StudioError` variants
  (Io / Parse / Validate) the frontend renders distinctly.
- `AuditPackView` React component renders every Article 11 Annex
  IV section: model ref, eval-set ref, promotion decision (per-
  reason rows with PASS/FAIL/INSF outcome badges), drift trigger
  table, data provenance datasets (digest + sample count + consent
  basis + redacted fields), training config (full deterministic
  record), promotion history (newest-first lineage table), revert
  instructions (with the alias-swap shell command rendered as a
  copy-friendly code block), and signature status (Signed —
  algorithm + short pubkey — vs Unsigned).
- Production-grade design discipline: neutral grays + one accent;
  semantic outcome palette (green/red/amber); JetBrains Mono /
  SF Mono on every digest, URI, ID; CSS variables for theming;
  built-in light + dark via `prefers-color-scheme`; no chrome,
  no animation, no emoji. Looks credible to a regulated-industry
  buyer.
- Frontend type discipline: `src/types.ts` hand-written mirror of
  `crucible_core::audit`. Schema-driven generation is a follow-up
  (non-trivial because of internally-tagged enums; we want to
  stay aligned to the canonical signed JSON shape).
- `apps/ui/README.md` + refreshed `apps/README.md` document the
  install + dev flow, the deliberate-out-of-workspace decision,
  the type-discipline plan, and every known limitation
  (read-only, no signature verification UI, no other doc-type
  viewers, no icons, no CI build).

Verified locally: `cargo check --workspace` clean (the workspace
is unchanged). Tauri shell + npm install + actual window run is
the user's first dev step — install pulls ~150–200 MB of
node_modules + ~300 MB of Tauri Rust deps, so it's not in a
session loop. `npm run tauri dev` opens a window, **Open audit
pack…** loads `examples/support.audit-pack-rich.json`, the viewer
renders all the typed sections.

*gRPC trainer driver landed — `loop run` can now drive a live Python worker:*
- New `crucible_loop::drivers::grpc::GrpcTrainer`. Holds an
  endpoint URI + a `GrpcTrainerRequest` template; per `train()`
  call it dials the worker (bounded connect timeout, default 5s),
  sends a `TrainingRequest` stamped with the run id, drains the
  streaming `TrainingProgress`, folds the terminal `Completion`
  into a `TrainedModel` or maps `Failure` to a typed
  `TrainingDriverError`. Init / Step / Checkpoint events are
  observed via `tracing` for operator visibility but don't affect
  the return value (Steps logged at debug to keep info-level
  orchestrator logs readable; aggregate count surfaces at
  Completion).
- Production-discipline notes documented inline: retry / backoff
  is the orchestrator's responsibility (driver fails closed);
  per-event deadlines aren't expressed (callers wrap in
  `tokio::time::timeout`); mTLS comes with the hardening slice.
- gRPC error → recoverability mapping: `Unavailable` /
  `DeadlineExceeded` / `Aborted` → recoverable; everything else
  → not. Connect failures are recoverable. Truncated streams
  (server closes without `Completion` or `Failure`) are
  non-recoverable contract violations.
- 6 unit tests against an in-process tonic mock server (reusing
  the public `crucible_worker_client::proto::trainer_server`
  types): happy path, Failure event maps to typed error,
  recoverable-flag round-trips, truncated-stream-fails-closed,
  connect-to-dead-endpoint-fails-recoverable, bare host:port
  auto-prefix.
- CLI `loop run` config: new `trainer.kind: grpc` variant with
  `addr`, `connectTimeoutSecs`, and a `request` block carrying
  base_model + adapter + datasetRef + epochs + batchSize +
  seedMaterial. `build_trainer` returns `Box<dyn TrainingDriver>`
  to dispatch between Fixed and Grpc.
- `examples/support.loop-grpc.yaml` exercises the full flow:
  `trainer.kind: grpc` against `127.0.0.1:50051`, the local
  evaluator scoring against the support eval set,
  `support.loop-grpc-audit-pack.json` + `.sig` committed as a
  byte-reproducible snapshot (Python worker derives Completion
  digest from run_id + total_steps; ed25519 signatures are RFC-
  8032 deterministic).
- CI cross-lang job extended: starts the Python worker (existing
  step), runs `loop run` against it, byte-diffs the emitted pack
  against the committed snapshot, then `audit verify`s the
  signature. Drift in either the Python dry-run output or the
  Rust orchestrator surfaces here.

Verified locally: 157 Rust tests (was 151; +6 GrpcTrainer), 9
Python tests, 2 cross-lang tests, clippy + fmt clean. Locally
the loop drove the live worker on 127.0.0.1:55057 to a Promote
outcome with a verified signature; two consecutive runs produced
byte-identical packs.

*ROUGE / BLEU pure-Rust slice landed — closes 2 of 5 Unimplemented eval-operator slots:*
- `crucible_evaluator` ships `Rouge` and `Bleu` operators.
  ROUGE-1, ROUGE-2, ROUGE-L variants (`variant: "rouge-1" |
  "rouge-2" | "rouge-l"`, plus aliased forms `r1` / `rouge1` /
  etc.). BLEU is sentence-level BLEU-4, canonical (no smoothing).
- Tokenizer: ASCII-lowercase + whitespace split. Deterministic,
  no language model, no stemming. Matches the convention used by
  the standard `rouge_score` Python library.
- ROUGE-N: multiset-clipped n-gram F1 (a candidate that repeats
  a unigram only gets credit up to the count present in the
  reference). ROUGE-L: length-of-LCS / O(n·m) DP, two-row
  rolling buffer for O(min(n, m)) memory.
- BLEU-4: geometric mean of n=1..4 precisions × brevity penalty.
  Orders the candidate is too short for are skipped; orders with
  zero clipped overlap collapse the whole score to 0.0 — the
  canonical, no-smoothing form. Smoothing variants (Chen-Cherry,
  Lin-Och) can land later as `Metric::Bleu { smoothing, .. }`
  without breaking the default. Documented inline why
  no-smoothing is the right default for eval-set authoring (loud
  signal to the operator that the candidate has no overlap).
- `Metric::Rouge` and `Metric::Bleu` gained `on: Option<String>`
  field — pulls the candidate/expected text from a named field
  or the JSON value at root when `None`. Existing serialized
  forms parse unchanged (serde default).
- New error variant `EvalOpError::BadRougeVariant` for
  `variant: "rouge-z"`-style typos.
- 15 new evaluator tests cover: identity = 1.0, zero-overlap = 0,
  hand-tractable partial-overlap values (rouge-1 partial, rouge-1
  clipped, rouge-l simple LCS, LCS correctness),
  bound-op-pulls-from-field, root-string variant, BLEU brevity
  penalty punishes short candidate, BLEU disjoint collapses to 0,
  BLEU partial-overlap-no-4gram collapses to 0, BadRougeVariant
  rejection.
- `Metric` schema regenerated; CI guards it.

Verified: 172 Rust tests (was 157; +15 ROUGE/BLEU + the
unimplemented-list test shrank by 2), 9 Python, 2 cross-lang,
clippy + fmt clean.

*Studio: read-only viewer matrix complete:*
- `read_audit_pack` IPC retired in favour of a `read_document(path)`
  dispatcher returning a tagged `LoadedDocument` enum
  (`auditPack | pipeline | evalSet | driftDoc | promotionRule`).
  Try-parse-each per type; first parser to succeed AND validate
  wins. Required-field set is disjoint across the five types so
  disambiguation is unambiguous. `StudioError::Unrecognised`
  carries per-candidate parser errors so an operator can see why
  nothing matched.
- Four new viewer components (`PipelineView`, `EvalSetView`,
  `DriftDocView`, `PromotionRuleView`) joined `AuditPackView`.
  Each renders a typed table view following the same design
  system: card-based sections, mono fonts on every ID / digest /
  URI, semantic outcome palette where applicable. Triggers
  display per-kind (cron / drift / manual / webhook); metric
  summaries call out which operators ship vs which fail-closed
  via a "unimplemented" badge; promotion rules show must-beat
  alongside guardrails alongside the on-win/on-lose action
  routing.
- Sidebar in `App.tsx` lists every open document with kind
  badge, name, basename. Operator can have multiple docs open
  and switch between them; ✕ closes a tab. Empty state when no
  docs open. `VITE_AUTOLOAD` accepts a comma-separated list of
  paths so dev workflows can boot multiple fixtures at once.
- TS types in `src/types.ts` extended to mirror Pipeline,
  EvalSet, DriftDoc, PromotionRule + every nested type. Still
  hand-written; documented as "must update when Rust changes"
  until JSON-Schema → TypeScript generation lands.

Verified: workspace `cargo check` / clippy / fmt clean (apps/ui
is intentionally outside the workspace; no Rust-side regressions).
Tauri shell + npm install + window run is the user's first dev
step. `npm run tauri dev` opens the studio; **Open document…**
sniffs and dispatches; the sidebar tracks open tabs.

*UI follow-on: React Flow canvas + audit-pack diff + dev launcher:*
- **Pipeline canvas** — `apps/ui/src/components/PipelineCanvas.tsx`
  uses `@xyflow/react` (React Flow v12). Custom `OperatorNode`
  card type renders kind + display name. Layout is a topological-
  rank-based BFS (Kahn's algorithm) when explicit positions aren't
  supplied; honors `position: {x, y}` hints when present. Edges
  show `from.port → to.port` as a smooth-step curve with mono
  labels. Background dots, MiniMap, Controls — all themed via the
  existing CSS variables to match the studio palette in light + dark.
- **Audit-pack diff view** —
  `apps/ui/src/components/AuditPackDiff.tsx`. Header on the
  AuditPackView gains a `Compare with…` button that opens a second
  pack via the file dialog. Side-by-side panes show a sectioned
  field-by-field comparison (Identity / Model ref / Eval set ref /
  Decision / Drift trigger / Training config / Data provenance /
  Lineage / Rollback). Differing rows highlighted with the
  insufficient-style amber palette; identical rows render plainly.
  Header summary counts the changed fields.
- **Dev launcher** — `scripts/run-studio.{ps1,sh}` builds the Rust
  workspace, sets up the Python trainer worker (deps + proto stubs +
  editable install on first run; binds `127.0.0.1:50051`), `npm
  install`s the Studio (first run only), exports `VITE_AUTOLOAD`
  pointing at all five committed sample documents, runs `npm run
  tauri dev` in the foreground. Stops the trainer worker on
  Ctrl-C / exit. PowerShell + Bash twins; first-run docs in
  `scripts/README.md`.
- **README.md** — replaced the Phase-0 placeholder with a polished
  GitHub landing page: tagline, the loop diagram, what's different
  vs the half-dozen vendor pieces, slice-by-slice status table,
  CLI walk-through, repository layout, architecture ASCII, the
  five production-discipline invariants, roadmap. Honest about
  what's deferred (real GPU training; LlmJudge / EmbeddingSimilarity /
  BertScore eval ops; MLflow / Temporal; mTLS; PDF audit-pack
  rendering; key-management UX).

*`registry` CLI verbs landed — six terminal-friendly inspectors:*
- `crucible registry list --root <path>` — tab-separated table of
  every pack id with decision / created-at / model digest.
- `crucible registry get --root <path> <pack-id>` — canonical JSON
  to stdout (pipe to `jq`).
- `crucible registry verify --root <path> --verifying-key <path>
  <pack-id>` — fetch + ed25519-verify in one step. Public-key
  mismatch is a distinct INVALID line vs cryptographic failure.
- `crucible registry champion get --root <path> <project>` —
  prints the live champion's pack id; exit 3 when no champion is
  set (matches the rest of the CLI's "valid query, no result" tier).
- `crucible registry champion set --root <path> <project>
  <pack-id>` — manual alias swap. Fails loud if the target pack
  isn't in the registry (defensive against typos).
- `crucible registry walk --root <path> <project>` — newest-first
  lineage of the current champion's chain. Champion entry tagged
  with `← champion`; ancestors pulled from the pack's
  `promotion_history`.
- CI loop-registry smoke extended to exercise list / champion get /
  walk / verify against the just-emitted v2 pack.
- README CLI walk-through gained a registry inspection section.

Verified: 172 Rust tests still green; clippy + fmt clean.

*Prometheus metrics slice landed — `loop run --metrics-addr` exposes a scrape endpoint:*
- `metrics` 0.24 (facade) + `metrics-exporter-prometheus` 0.16 added
  to workspace deps. Library crates (`crucible-core`, `crucible-loop`)
  pull only the facade — without an installed recorder every macro is
  a no-op, so the existing one-shot CLI flows pay zero overhead by
  default.
- Instrumentation lives at every interesting boundary inside the
  pure crates so future agents (orchestrator service, scheduler,
  crash recovery) inherit it for free:
  - `crucible_loop::execute_loop` records
    `crucible_loop_phases_total{phase, outcome}` +
    `crucible_loop_phase_duration_seconds{phase}` summary at every
    phase boundary (drift_check / train / eval / promote / audit;
    outcome ∈ ok / failed). Run terminus emits
    `crucible_loop_runs_total{outcome}` (no_drift / training_failed /
    eval_failed / promoted / rejected / needs_review).
  - `crucible_core::drift::evaluate` emits
    `crucible_drift_signal_value{signal, kind}` gauge,
    `crucible_drift_signal_trips_total{signal, kind}` counter on a
    Tripped outcome, and `crucible_drift_evaluations_total{outcome}`
    on report emit.
  - `crucible_core::promotion::decide` emits
    `crucible_promotions_total{decision}`.
  - `crucible_core::audit::sign` emits
    `crucible_audit_packs_emitted_total`.
- CLI gained `loop run --metrics-addr <host:port>`. When set: the
  CLI builds a multi-thread tokio runtime (so the exporter's HTTP
  listener and the loop's gRPC client can run concurrently),
  installs `metrics_exporter_prometheus::PrometheusBuilder` against
  the parsed `SocketAddr`, runs the loop, and **stays alive on
  Ctrl-C** so a Prometheus scraper can pull the final counters
  before the process exits. When omitted, the runtime stays
  `current_thread` and the CLI exits as soon as the loop finishes
  — same shape as before, no overhead added. Install failure is
  fatal (silent fallback would hide a misconfigured deploy).
- Naming convention: `crucible_<subsystem>_<noun>` prefix; `_total`
  suffix for counters; `_seconds` for time. Histograms emerge as
  Prometheus summaries (the exporter's default).
- README gained a Prometheus metrics section listing every metric
  + label set, plus a worked example. Roadmap updated to remove
  Prometheus from the production-hardening item.

Verified: smoke test against `support.loop.yaml` with
`--metrics-addr 127.0.0.1:9099` returned 5 metric families on
`/metrics` (counters: runs_total, promotions_total, phases_total,
audit_packs_emitted_total; summary: phase_duration_seconds) with
correct labels and counts. Loop ran to Promote; Ctrl-C cleanly
released the listener. The metrics call sites are exercised by the
existing unit tests in each module; no new dev-deps required.
Workspace builds clean with the added `signal` feature on tokio.

*Production hardening — deadline propagation, keyring-backed signing, mTLS:*

Three independent slices, all tested + smoke-verified end-to-end.

- **Deadline propagation.** `crucible_worker_client::TrainerClient`
  gained `health_check_with_timeout(Duration)` and
  `start_training_with_timeout(req, Duration)` — both set tonic's
  `grpc-timeout` header so the server cancels its own work on
  expiry. `GrpcTrainer` now carries `request_deadline` (initial RPC
  bound) and `event_deadline` (per-event stream-stall bound, wrapped
  via `tokio::time::timeout` around `stream.next()`). Per-event
  timeouts surface as `TrainingDriverError { recoverable: true }`.
  CLI: `loop run`'s `trainer.kind: grpc` YAML accepts
  `requestDeadlineSecs` + `eventDeadlineSecs`; `trainer health`
  gained `--timeout-secs`. 3 new tests:
  `health_check_with_timeout_fires_on_slow_server` (worker-client),
  `event_deadline_fires_on_stalled_stream` /
  `event_deadline_does_not_fire_on_steady_stream` (loop, both with
  a `StallingBackend` mock that delays each event by a configured
  duration).
- **`audit keygen` + keyring-backed signing.** New
  `crucible_core::audit::generate_keypair() -> (sk_hex, vk_hex)`
  using `ed25519_dalek::SigningKey::generate` over `OsRng`, plus
  `derive_verifying_key(sk_hex)` for keyring-side validation.
  `crucible-cli` gained a `signing_key` module that resolves a URI
  string (`./path` | `file:./path` | `keyring:<service>:<account>`)
  to a hex signing key — backed by the `keyring` crate v3 with
  platform-native backends only (Windows Credential Manager / macOS
  Keychain / linux-keyutils; no DBus dep). `audit emit` and
  `loop run`'s `signingKey` YAML field both accept the URI form;
  bare paths still work for back-compat. New `audit keygen` verb
  mints a keypair to a verifying-key file plus optional file and/or
  keyring destinations (at least one required), with `--force`
  required to overwrite. 3 new core tests
  (`generate_keypair_round_trips_through_sign_and_verify`,
  `generate_keypair_yields_fresh_keys_each_call`,
  `derive_verifying_key_rejects_bad_input`) + 5 CLI parser tests
  for the URI scheme. Smoke-verified on Windows: keygen → store in
  Credential Manager → emit → verify with separate VK file all work.
- **mTLS on the gRPC trainer boundary.** `tonic = { features =
  ["tls"] }` enables the tokio-rustls path (pure-Rust on every
  platform — no OpenSSL / SChannel dep). New `TlsConfig` in
  `crucible_worker_client` carries CA bundle / client cert / client
  key as PEM bytes plus an optional `domain_name` SAN override.
  `TrainerClient::connect_with_tls` upgrades `http://` → `https://`
  and drives the TLS handshake; `GrpcTrainer::with_tls(...)` wires
  the config in. Python worker (`server.serve(bind, tls=…)`) and
  CLI entrypoint gained `--tls-server-cert / --tls-server-key /
  --tls-client-ca` flags — `--tls-client-ca` set ⇒ `require_client_auth=True`.
  `loop run` YAML's `trainer.tls` block carries the three PEM paths
  plus optional `domainName`; missing PEM files surface as typed
  parse errors. New dev-only `cargo run --example gen_test_certs`
  using `rcgen` mints a CA + server cert (with `localhost` /
  `127.0.0.1` / `::1` SANs) + client cert (clientAuth EKU); committed
  under `examples/tls/`. 2 new Rust tests
  (`mtls_happy_path_returns_trained_model`,
  `mtls_rejects_client_without_cert`) using fresh in-test rcgen
  certs against a tonic mTLS server in-process; 2 new Python tests
  (`test_mtls_server_accepts_a_valid_client_cert`,
  `test_mtls_server_rejects_a_plain_client`) covering the server side.
  End-to-end smoke: started the Python worker on `127.0.0.1:50443`
  with `--tls-server-cert/--tls-server-key/--tls-client-ca`, ran
  `loop run --config examples/support.loop-grpc-mtls.yaml` against
  it — Rust client mTLS-handshook with the Python server, drove a
  full Promote outcome through training+eval+audit, and the emitted
  pack verified against the committed verifying key.

Verified locally: 185 Rust tests (was 175; +3 deadline + 2 mTLS in
loop crate, +1 deadline in worker-client, +3 keygen in core, +5
URI parser in CLI), 11 Python tests (was 9; +2 mTLS), 2 cross-lang
tests, clippy `-D warnings` clean, `cargo fmt --check` clean. The
manual cross-lang mTLS smoke produces a verifying audit pack;
wiring an automated CI smoke for that path is a follow-on (the
CI cross-lang job already starts the Python worker, so adding a
TLS variant is a small extension).

**Still ahead, multi-session each.** The remaining UI surfaces are
genuine multi-session deliverables; trying to half-ship any of
them in a single session is worse than naming them as TODO:

1. **Editing forms** — JSON-Schema-to-form generation across the
   five doc types' internally-tagged enum variants. Once one doc
   type's editor lands the pattern's reusable.
2. **Eval workbench** — per-metric score histograms, golden diff
   view, judge-output inspection. Phase 2's UI surface; needs
   new IPC for running eval against a pre-trained model.
3. **Tauri release-bundle hardening** — icons, code signing
   identity, MSI/DMG/AppImage targets, bundle layout. Gates on
   shared signing infra from the production-hardening slice.

Phase 1 real training still needs a GPU and waits on hardware.
Other CPU-runnable options unchanged:

a. gRPC trainer driver — `drivers::grpc::GrpcTrainer` wrapping
   `TrainerClient`. Selectable from loop yaml as `trainer.kind:
   grpc`.
b. ROUGE / BLEU pure-Rust implementations — fills two of the
   `Unimplemented` slots in the local evaluator without needing
   external models.
c. `registry` CLI verbs — `registry put`, `registry get`,
   `registry champion get/set`, `registry list`, `registry walk`
   for human inspection without writing Rust.
d. Production hardening — mTLS on the gRPC boundary, keyring-
   backed signing (`audit keygen` CLI verb), deadline propagation
   through `TrainerClient`.
