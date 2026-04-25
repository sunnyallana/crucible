# Schemas

JSON Schemas for the document formats: `.crucible.yaml`, `.eval.yaml`,
`.drift.yaml`, `.model.yaml` (promotion rules). Generated from the
Rust types in `crates/crucible-core` via `schemars`. CI regenerates
every file on each PR and fails if the committed copy drifts from the
Rust types — keep them in lockstep.

Regenerate locally:

```
cargo run --quiet --bin crucible -- schema pipeline  > schemas/crucible-pipeline-1.0.json
cargo run --quiet --bin crucible -- schema eval      > schemas/crucible-eval-1.0.json
cargo run --quiet --bin crucible -- schema promotion > schemas/crucible-promotion-1.0.json
cargo run --quiet --bin crucible -- schema drift     > schemas/crucible-drift-1.0.json
cargo run --quiet --bin crucible -- schema audit     > schemas/crucible-audit-1.0.json
```

Shipped:
- `crucible-pipeline-1.0.json`  — the `.crucible.yaml` shape (Phase 0)
- `crucible-eval-1.0.json`      — eval sets (Phase 2 slice)
- `crucible-promotion-1.0.json` — promotion rules / `.model.yaml` (Phase 4 slice)
- `crucible-drift-1.0.json`     — drift-signal specs / `.drift.yaml` (Phase 4 slice)
- `crucible-audit-1.0.json`     — audit packs (Phase 6 slice — signed on emit)
