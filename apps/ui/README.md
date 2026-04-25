# Crucible Studio

Tauri 2 desktop app for Crucible. **Read-only viewer** for every
Crucible document type:

| Type | File | Renders |
|---|---|---|
| Audit pack | `*.json` | Article 11 Annex IV sections — model, eval-set ref, promotion decision with reasons, drift trigger, data provenance, training config, change history, rollback runbook, signature status |
| Pipeline | `*.crucible.yaml` | nodes, edges, parameters, triggers (cron/drift/manual/webhook) |
| Eval set | `*.eval.yaml` | metric catalog with per-kind summaries, golden table |
| Drift document | `*.drift.yaml` | declared signals with kind, threshold, window, cooldown, kernel params |
| Promotion rule | `*.model.yaml` | must-beat / must-not-regress checks, outcome routing |

Multiple documents can be open at once — a sidebar lets the
operator navigate between them. The right viewer is picked
automatically by content sniffing on the Rust side (try-parse-each;
required-field set is disjoint enough to disambiguate cleanly).

This is **not** the canvas designer or an editing surface. Those
are multi-session arcs. Today's deliverable is a credible visual
review tool — what an operator or auditor sees when reviewing
what the orchestrator did + what was authored.

## What's here

```
apps/ui/
├── package.json              vite + react + tauri-cli
├── vite.config.ts
├── tsconfig.json / tsconfig.node.json
├── index.html
├── src/                      React + TypeScript
│   ├── main.tsx              entry
│   ├── App.tsx               window shell, sidebar, open dialog, error states
│   ├── App.css               full design system (CSS variables, dark + light)
│   ├── types.ts              hand-written mirrors of crucible_core types
│   └── components/
│       ├── AuditPackView.tsx
│       ├── PipelineView.tsx       (also exports shared DocHeader + Section)
│       ├── EvalSetView.tsx
│       ├── DriftDocView.tsx
│       └── PromotionRuleView.tsx
└── src-tauri/                Rust backend
    ├── Cargo.toml            depends on crucible-core for every doc type
    ├── tauri.conf.json
    ├── capabilities/default.json
    └── src/
        ├── lib.rs            #[tauri::command] read_document + read_signature
        └── main.rs           entry
```

The Rust side depends on `crates/crucible-core` via path so every
document deserialization uses the canonical types — no duplication
of validation logic. The IPC `read_document` returns a tagged
`LoadedDocument` enum; the frontend dispatches viewers on the tag.

## Build + run (development)

```bash
cd apps/ui
npm install                   # ~150–200 MB of node_modules + Tauri CLI
npm run tauri dev             # boots Vite + the Rust app, opens a window
```

`npm run tauri dev` runs:
1. `vite` on `127.0.0.1:1420` (the React UI).
2. `cargo run` on `src-tauri/` (the Rust app + WebView).

First run pulls Tauri's Rust deps (~300 MB target dir). Subsequent
runs are fast.

To auto-load one or more documents on startup, set
`VITE_AUTOLOAD` to a comma-separated list of paths before `tauri
dev`:

```bash
# bash — auto-load every shipped fixture
VITE_AUTOLOAD="$(pwd)/../../examples/support.audit-pack-rich.json,\
$(pwd)/../../examples/support.crucible.yaml,\
$(pwd)/../../examples/support.eval.yaml,\
$(pwd)/../../examples/support.drift.yaml,\
$(pwd)/../../examples/support.model.yaml" npm run tauri dev
# PowerShell — same idea
$env:VITE_AUTOLOAD = "$pwd\..\..\examples\support.audit-pack-rich.json,..."
npm run tauri dev
```

Otherwise, click **Open document…** in the topbar — the file
dialog accepts `.json`, `.yaml`, and `.yml`; the studio sniffs
the content and picks the right viewer. Audit packs auto-load
their sibling `.json.sig` when present.

## Build (release)

```bash
npm run tauri build
```

Will fail on the icon step today — `tauri.conf.json` declares
`bundle.active: false` so this slice intentionally skips
production bundling. Icons + signing identity land in a Phase 9
hardening slice; for now, `npm run tauri dev` is the target.

## Platform notes

| OS | Status |
|---|---|
| Windows | Primary target. Uses bundled WebView2. |
| macOS | Should work via WKWebView; not exercised this slice. |
| Linux | Needs `webkit2gtk-4.1`, `libsoup3`, etc. — distro-specific install. |

## Why this is outside the Cargo workspace

`apps/ui/src-tauri` is **not** a `crates/crucible-*` workspace
member. Tauri's build script generates code into `gen/` and the
release path produces ~hundreds-of-MB platform binaries; mixing
that with `crates/`' build cache balloons the workspace tree. The
Rust crate still uses a path dep on `crucible-core` so changes
ripple correctly.

## Type discipline

`src/types.ts` is **hand-written** to mirror the Rust types in
`crates/crucible-core/src/{audit,pipeline,eval,drift,promotion}.rs`.
When you change any of those, **update `types.ts` by hand**. The
schema CI step catches drift in the JSON shape but won't catch
TypeScript falling behind. A JSON-Schema → TypeScript generator is
a follow-up — non-trivial because of the internally-tagged enums
(`promotionDecision`, `signalSamples`, `triggers`, `metrics`,
`actions`) and we want to stay matched to the canonical JSON shape
the audit pack signs over.

## Document-type sniffing

Tauri's `read_document(path)` doesn't trust the file extension —
it reads the body and tries each parser:

1. `AuditPack::from_json` (only natively-JSON document).
2. `Pipeline::from_yaml` + `validate`.
3. `EvalSet::from_yaml` + `eval::validate`.
4. `DriftDoc::from_yaml` + `drift::validate`.
5. `PromotionRule::from_yaml` + `promotion::validate`.

The required-field set is disjoint across the five types
(pipelines have `nodes`, eval sets have `goldens`, drift docs have
`signals`, promotion rules have `mustBeatOn`+`minEvalSize`+`onWin`,
audit packs have `packId`+`promotionDecision`), so the first
parser that succeeds AND validates is the right one. If nothing
matches, `StudioError::Unrecognised` carries the per-candidate
parser-error detail so the operator can see why.

## Known limitations (today)

- **Read-only** — no editing surfaces for any document type yet.
  Packs are signed; mutation would invalidate the signature. The
  other four types are authored as YAML in an editor today;
  schema-driven editing forms are a follow-up slice.
- **No signature *verification*** — the studio reports the
  envelope's algorithm + public key + digest, but doesn't
  cryptographically verify the bundle. That requires a
  verifying-key-management UX which doesn't exist yet. Use
  `crucible audit verify` from the CLI for now.
- **Multi-document but no comparison view** — multiple documents
  can be open via the sidebar; diff/compare across two of them
  (e.g. two audit packs from a lineage) is a follow-up.
- **No canvas / pipeline graph rendering** — pipelines render as
  tables today. React Flow integration is the headline Phase 3
  capstone, not a single-session deliverable.
- **No eval workbench** — golden diff view, score histograms,
  judge-output inspection. Phase 2's UI surface, not shipped.
- **No icons / production bundle** — see "Build (release)" above.
- **No CI** — building Tauri on the GH Actions matrix needs
  webkit deps on Linux + WebView2 on Windows, which we'll add
  with the hardening slice. Today the studio source is committed
  but not CI-built; the `crucible-core` types it depends on are
  fully tested.

## Why a desktop app at all

Per `PLAN.md` §13: regulated-industry buyers run on-prem in
air-gapped DMZs. A single-binary desktop client is simpler to
deploy than a hosted web app inside that perimeter. Tauri 2's
WebView-based shell gives us a 30 MB binary that ships HTML/JS in
the same artifact, no reverse proxy, no certs to manage.
