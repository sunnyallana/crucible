# Example documents

Canonical sample inputs paired across crates + the CLI. Every
`cargo test` and the CI smoke-test matrix runs against these, so
edits here ripple through a lot of tests — prefer additive changes.

## Files

- `support.crucible.yaml` — 6-node pipeline with cron + drift triggers.
- `support.eval.yaml` — eval set with 5 goldens + 3 metrics (one LLM-judge guardrail).
- `support.model.yaml` — promotion rule. Demo-scale `minEvalSize`.
- `support.champion-scores.json` / `support.challenger-scores.json` — paired scores for 20 goldens, designed to Promote.
- `support.drift.yaml` — 3 drift signals (embedding MMD, eval-score PSI, null rate).
- `support.drift-reference.json` / `support.drift-current.json` — samples keyed by signal id, designed to report ok.
- `support.promotion-decision.json` / `support.drift-report.json` / `support.audit-context.json` — pre-computed inputs fed to `audit emit`.
- `support.audit-pack.json` + `.sig` — committed output of `audit emit` with the **minimal** context; CI verifies the signature every run. Demonstrates byte-repro for the minimal pack shape.
- `support.audit-context-rich.json` — same shape as the minimal context plus the four typed-content fields (data provenance, training config, promotion history, revert instructions) populated. The reference for what an Article 11 Annex IV pack contains end-to-end.
- `support.audit-pack-rich.json` + `.sig` — committed output of the rich emit. CI verifies + diffs for byte-repro to catch typed-field serde drift.
- `support.loop.yaml` — loop-run config (fixed evaluator with pre-computed scores).
- `support.loop-audit-pack.json` + `.sig` — committed output of the fixed-evaluator `loop run`; CI verifies + re-emits-and-diffs.
- `support.local-eval.yaml` — eval set restricted to operators the `crucible-evaluator` crate ships (ExactMatch, SetMembership) — pairs with the local-evaluator demo.
- `support.local-candidate-outputs.json` — per-golden candidate outputs the local evaluator scores against the eval set's expected.
- `support.local-model.yaml` — promotion rule for the local-evaluator demo (5-golden minimum, no LlmJudge guardrail until the LLM-judge driver lands).
- `support.local-champion-scores.json` — paired champion scores for the local-evaluator demo.
- `support.loop-local.yaml` — loop-run config driving the full pipeline through the local evaluator. Closes the "callers hand in pre-computed scores" gap.
- `support.loop-local-audit-pack.json` + `.sig` — committed output of the local-evaluator `loop run`.
- `support.loop-registry.yaml` — loop-run config that wires in `crucible-registry` for persistent lineage. CLI pre-loads the previous champion, populates `promotion_history` + `revert_instructions`, emits, persists, swaps the alias.
- `support.loop-registry-audit-pack.json` + `.sig` — committed first-run output (clean registry; empty history). CI re-runs, byte-diffs.
- `support-registry/` — gitignored runtime state directory the loop creates / mutates.
- `support.loop-grpc.yaml` — loop-run config with `trainer.kind: grpc`. Drives a **live** Python worker over gRPC; pair with `python -m crucible_trainer --bind 127.0.0.1:50051`. The cross-language CI job runs this against the worker it spins up.
- `support.loop-grpc-audit-pack.json` + `.sig` — committed snapshot from a successful gRPC-driven run; CI byte-diffs to catch drift between the Python dry-run worker and the Rust orchestrator.
- `audit-signing.key` / `audit-verifying.key` — **demo-only** ed25519 keypair, hex-encoded, derived from a known all-zero-rising seed. Matches the test helper in `crucible-core::audit::tests`. Replace with a real keypair for anything non-demo.

## Wiring the loop end-to-end

```
cargo run --bin crucible -- validate        examples/support.crucible.yaml
cargo run --bin crucible -- eval-validate   examples/support.eval.yaml
cargo run --bin crucible -- promote-check   examples/support.model.yaml \
                                            examples/support.champion-scores.json \
                                            examples/support.challenger-scores.json
cargo run --bin crucible -- drift-check     examples/support.drift.yaml \
                                            examples/support.drift-reference.json \
                                            examples/support.drift-current.json
cargo run --bin crucible -- loop run        --config examples/support.loop.yaml
cargo run --bin crucible -- audit verify    examples/support.loop-audit-pack.json \
                                            examples/support.loop-audit-pack.json.sig \
                                            --verifying-key examples/audit-verifying.key
```
