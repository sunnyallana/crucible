//! The closed-loop orchestrator — the Crucible USP in one function.
//!
//! [`execute_loop`] takes a [`LoopConfig`] and two driver trait
//! objects (trainer + evaluator) and runs the full
//! drift → train → eval → promote → audit pipeline, producing a
//! signed audit pack as the only externally-visible artifact.
//!
//! # Production-discipline invariants
//!
//! Every guarantee below is a load-bearing commitment to the
//! regulated-industries customer. Violating any of them weakens the
//! auditability claim that is the product's reason to exist.
//!
//! 1. **Determinism.** Given identical `LoopConfig` + identical
//!    driver responses, two runs produce byte-identical audit packs.
//!    There is no `SystemTime::now()`, no thread-local RNG, no
//!    `HashMap` iteration (everything is `BTreeMap`), no wall-clock
//!    side channel. `created_at` and `pack_id` are caller-supplied.
//! 2. **Typed errors.** [`LoopError`] enumerates every failure mode
//!    with enough context for the auditor. `source()` chains to the
//!    underlying error (drift / promotion / audit / driver) so the
//!    root cause is always reachable from a single `anyhow::Chain`
//!    walk.
//! 3. **No hidden I/O.** The orchestrator does no file I/O and no
//!    network I/O itself — all of that is behind the driver traits.
//!    Testing with mocks exercises every branch without real
//!    infrastructure.
//! 4. **Structured observability.** Every phase enters a `tracing`
//!    span carrying `run_id`. Callers opt into the subscriber
//!    (`tracing_subscriber::fmt`); the orchestrator emits events,
//!    doesn't configure output.
//! 5. **Conservative outcome folding.** A drift-tripped run that
//!    proceeds through training and then fails promotion on a
//!    guardrail is reported as `Rejected`, not `Promoted` — evidence
//!    of regression beats evidence of drift, same fold as
//!    `promotion::decide`.
//!
//! # Scope today vs next
//!
//! Shipped today: the state machine and the driver abstractions.
//! The `EvalDriver` stub a caller ships for this slice returns
//! caller-supplied scores; the real eval runner (Phase 2's `eval.run`
//! operator) slots in as a new impl without touching the loop.
//! Training driver wraps `crucible_worker_client::TrainerClient`
//! today; real trainers (GPU) slot in the same way.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod drivers;

use std::time::Instant;

use async_trait::async_trait;
use crucible_core::{
    audit::{
        self, AuditError, AuditPack, AuditSignature, AuditValidationError, DataProvenance,
        EvalSetRef, ModelRef, PromotionRecord, RevertInstructions, TrainingConfig,
    },
    drift::{self, DriftDoc, DriftReport, DriftSamples, DriftValidationError},
    promotion::{self, PromotionDecision, PromotionRule, PromotionValidationError, ScoreMatrix},
    SCHEMA_VERSION,
};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// The complete input to one loop execution.
///
/// Every field is required on purpose — no `Default`, no
/// implicit-now-ness, no optional "we'll fill it in later" fields.
/// The caller (orchestrator service, scheduled cron, manual CLI)
/// owns the full picture before handing it in.
#[derive(Debug, Clone)]
pub struct LoopConfig {
    /// Correlation id. Flows through every tracing span and ends up
    /// in the training worker's logs + the audit pack's `pack_id`.
    /// UUIDv7 recommended.
    pub run_id: String,

    /// Why the run fired — drift vs. scheduled vs. manual. Drift
    /// runs carry the doc + reference/current samples.
    pub trigger: LoopTrigger,

    /// Pointer to the model being evaluated. Lifted verbatim into
    /// the audit pack's `model_ref`.
    pub model_ref: ModelRef,

    /// Pointer to the eval set scores will be measured against.
    pub eval_set_ref: EvalSetRef,

    /// The promotion rule the challenger must clear.
    pub promotion_rule: PromotionRule,

    /// Champion scores against `eval_set_ref`. Caller-supplied
    /// because they're often pre-computed (last promotion captured
    /// them) and re-scoring adds latency + non-determinism.
    pub champion_scores: ScoreMatrix,

    /// Wall-clock time to stamp on the audit pack, as an ISO-8601
    /// string. NOT auto-generated — byte-reproducibility requires
    /// the caller owns this.
    pub created_at: String,

    /// Stable id for the audit pack. Typically UUIDv7 minted at
    /// emit time. Distinct from `run_id` so the registry can
    /// distinguish two emits of the same logical event.
    pub pack_id: String,

    /// Hex-encoded 32-byte ed25519 signing key.
    pub signing_key_hex: String,

    /// Optional Article 11 Annex IV typed slots. The loop itself
    /// stays pure: it doesn't read a registry. Callers (the
    /// orchestrator service or `loop run` CLI) are responsible for
    /// preparing these — typically by reading the previous champion
    /// pack via `crucible-registry::prepare_lineage` and dropping
    /// the result here. Each defaults to "absent" so a registry-
    /// less run still produces a valid (minimal) pack.
    #[doc(hidden)]
    pub data_provenance: Option<DataProvenance>,
    /// Same — see `data_provenance`.
    #[doc(hidden)]
    pub training_config: Option<TrainingConfig>,
    /// Same — see `data_provenance`.
    #[doc(hidden)]
    pub promotion_history: Vec<PromotionRecord>,
    /// Same — see `data_provenance`.
    #[doc(hidden)]
    pub revert_instructions: Option<RevertInstructions>,
}

/// What triggered this loop run. Determines whether drift is
/// evaluated or skipped.
#[derive(Debug, Clone)]
pub enum LoopTrigger {
    /// Drift-triggered run. The doc is evaluated against the paired
    /// samples; if nothing trips, the loop short-circuits with
    /// [`LoopOutcome::NoDriftDetected`].
    Drift {
        /// Drift configuration document.
        doc: DriftDoc,
        /// Reference-window samples.
        reference: DriftSamples,
        /// Current-window samples.
        current: DriftSamples,
    },
    /// Cron-scheduled run — proceed straight to training.
    Scheduled,
    /// Human-initiated run — proceed straight to training.
    Manual,
}

// ---------------------------------------------------------------------------
// Driver traits
// ---------------------------------------------------------------------------

/// The loop's view of a training worker. Obscures whether the real
/// impl calls into a Python gRPC worker (via
/// `crucible_worker_client::TrainerClient`), runs a local CPU stub,
/// or talks to a managed service — the orchestrator doesn't care,
/// and neither do the tests.
#[async_trait]
pub trait TrainingDriver: Send + Sync {
    /// Run training to completion. Implementations drain the streaming
    /// `TrainingProgress` events and return the terminal outcome.
    async fn train(&mut self, run_id: &str) -> Result<TrainedModel, TrainingDriverError>;
}

/// Terminal result of a training run from the loop's perspective.
/// Mirrors the `Completion` variant of the Trainer wire protocol.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainedModel {
    /// Object-store URI for the final weights.
    pub model_uri: String,
    /// `sha256:<hex>` content digest of the model artifact.
    pub digest: String,
    /// Total steps actually executed.
    pub total_steps: u64,
}

/// Error from a training driver. Free-form string payload because
/// the specific cause (CUDA OOM, dataset fetch failure, worker
/// crash) is framework-specific and the loop just needs to know the
/// run failed + whether retry is worth trying.
#[derive(Debug, Clone, Error, PartialEq)]
#[error("training driver failed: {reason} (recoverable: {recoverable})")]
pub struct TrainingDriverError {
    /// Human-readable failure summary — lands in the audit trail.
    pub reason: String,
    /// Hint from the driver — orchestrator uses this for retry policy.
    pub recoverable: bool,
}

/// Eval driver — scores a trained model against the paired eval set.
///
/// For the current slice, the driver's job is to produce a
/// `ScoreMatrix`; real impls run the eval operators (exactMatch,
/// llmJudge, etc.) from `crucible_core::eval`. A test driver returns
/// caller-supplied scores without executing anything.
#[async_trait]
pub trait EvalDriver: Send + Sync {
    /// Score `model` against the eval set referenced in the loop config.
    async fn score(&mut self, model: &TrainedModel) -> Result<ScoreMatrix, EvalDriverError>;
}

/// Error from an eval driver.
#[derive(Debug, Clone, Error, PartialEq)]
#[error("eval driver failed: {reason}")]
pub struct EvalDriverError {
    /// Human-readable failure summary.
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Outcome
// ---------------------------------------------------------------------------

/// The loop's terminal observation.
///
/// Every variant except `NoDriftDetected` carries enough material
/// for the auditor to reconstruct the decision — the audit pack and
/// its signature envelope for Promote/Reject/NeedsReview; the
/// specific failure reason + the drift report (if the run got that
/// far) for the failure modes.
#[derive(Debug, Clone, PartialEq)]
pub enum LoopOutcome {
    /// Drift-triggered run where no signal tripped. Loop exits
    /// without training — saves compute and avoids noisy retraining.
    NoDriftDetected {
        /// The drift report so callers can audit why nothing tripped.
        report: DriftReport,
    },
    /// Training driver returned an error. No pack emitted — a
    /// training failure is not an auditor-facing artifact, it's an
    /// operational incident.
    TrainingFailed {
        /// Drift report if drift triggered the run; `None` for
        /// Scheduled / Manual.
        drift_report: Option<DriftReport>,
        /// Driver error surfaced from the training backend.
        error: TrainingDriverError,
    },
    /// Eval driver returned an error. As with TrainingFailed, no
    /// pack is emitted.
    EvalFailed {
        /// Drift report if applicable.
        drift_report: Option<DriftReport>,
        /// Completed training (so a human can inspect the partial
        /// artifact).
        trained: TrainedModel,
        /// Driver error.
        error: EvalDriverError,
    },
    /// Promotion rule cleared — challenger is the new champion.
    Promoted {
        /// The decision record — lands inside `pack`.
        decision: PromotionDecision,
        /// Signed audit pack.
        pack: AuditPack,
        /// Detached signature envelope.
        envelope: AuditSignature,
    },
    /// Promotion rule failed — challenger dropped. Still emits a
    /// signed pack because the auditor needs to see the rejection.
    Rejected {
        /// The decision record.
        decision: PromotionDecision,
        /// Signed audit pack (documents the rejection).
        pack: AuditPack,
        /// Detached signature envelope.
        envelope: AuditSignature,
    },
    /// Insufficient evidence to decide. Pack is still emitted so the
    /// human reviewer has the same material the loop saw.
    NeedsReview {
        /// The decision record.
        decision: PromotionDecision,
        /// Signed audit pack.
        pack: AuditPack,
        /// Detached signature envelope.
        envelope: AuditSignature,
    },
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors raised *before* the loop can produce a [`LoopOutcome`] —
/// specifically invalid config. Driver failures and rule rejections
/// are *outcomes*, not errors, because they have an auditor-visible
/// story to tell; only configuration problems get the error path.
#[derive(Debug, Error)]
pub enum LoopError {
    /// Drift document failed validation.
    #[error("drift document is invalid: {0}")]
    DriftInvalid(#[from] DriftValidationError),

    /// Promotion rule failed validation.
    #[error("promotion rule is invalid: {0}")]
    RuleInvalid(#[from] PromotionValidationError),

    /// Audit pack failed shape validation after assembly. Practically
    /// unreachable if callers pass well-formed model/eval refs; we
    /// still check so a bug in assembly surfaces as a typed error.
    #[error("assembled audit pack failed validation: {0}")]
    AuditInvalid(#[from] AuditValidationError),

    /// Signing failed (bad key material).
    #[error("audit-pack signing failed: {0}")]
    AuditSigning(#[from] AuditError),
}

// ---------------------------------------------------------------------------
// execute_loop — the state machine
// ---------------------------------------------------------------------------

/// Run the full loop to terminal outcome.
///
/// The order is fixed and every phase is a separate tracing span so
/// the flow is reconstructable from logs alone: `drift_check` →
/// `train` → `eval` → `promote` → `audit`. Training/eval phases are
/// skipped when the trigger short-circuits them.
pub async fn execute_loop(
    config: LoopConfig,
    trainer: &mut dyn TrainingDriver,
    evaluator: &mut dyn EvalDriver,
) -> Result<LoopOutcome, LoopError> {
    let run_id = config.run_id.clone();
    let span = tracing::info_span!("loop", run_id = %run_id);
    let _guard = span.enter();

    // Validate config up front — better to fail fast on a
    // mis-authored promotion rule than partway through a 3-hour run.
    promotion::validate(&config.promotion_rule)?;
    if let LoopTrigger::Drift { doc, .. } = &config.trigger {
        drift::validate(doc)?;
    }

    // Phase 1 — drift check (if applicable)
    let drift_report = match &config.trigger {
        LoopTrigger::Drift {
            doc,
            reference,
            current,
        } => {
            let t = Instant::now();
            let drift_span = tracing::info_span!("phase.drift_check");
            let report = drift_span.in_scope(|| drift::evaluate(doc, reference, current));
            record_phase("drift_check", "ok", t.elapsed());
            tracing::info!(
                tripped = report.tripped,
                insufficient = report.insufficient,
                elapsed_ms = t.elapsed().as_millis() as u64,
                "drift check complete"
            );
            if !report.tripped {
                tracing::info!("no drift tripped — short-circuit");
                record_outcome("no_drift");
                return Ok(LoopOutcome::NoDriftDetected { report });
            }
            Some(report)
        }
        LoopTrigger::Scheduled | LoopTrigger::Manual => {
            tracing::info!(trigger = ?config.trigger, "skipping drift check");
            None
        }
    };

    // Phase 2 — training
    let trained = {
        let t = Instant::now();
        let train_span = tracing::info_span!("phase.train");
        let res = train_span.in_scope(|| trainer.train(&run_id));
        match res.await {
            Ok(m) => {
                record_phase("train", "ok", t.elapsed());
                tracing::info!(
                    digest = %m.digest,
                    total_steps = m.total_steps,
                    elapsed_ms = t.elapsed().as_millis() as u64,
                    "training complete"
                );
                m
            }
            Err(err) => {
                record_phase("train", "failed", t.elapsed());
                tracing::error!(reason = %err.reason, recoverable = err.recoverable, "training failed");
                record_outcome("training_failed");
                return Ok(LoopOutcome::TrainingFailed {
                    drift_report,
                    error: err,
                });
            }
        }
    };

    // Phase 3 — eval
    let challenger_scores = {
        let t = Instant::now();
        let eval_span = tracing::info_span!("phase.eval");
        let res = eval_span.in_scope(|| evaluator.score(&trained));
        match res.await {
            Ok(scores) => {
                record_phase("eval", "ok", t.elapsed());
                tracing::info!(elapsed_ms = t.elapsed().as_millis() as u64, "eval complete");
                scores
            }
            Err(err) => {
                record_phase("eval", "failed", t.elapsed());
                tracing::error!(reason = %err.reason, "eval failed");
                record_outcome("eval_failed");
                return Ok(LoopOutcome::EvalFailed {
                    drift_report,
                    trained,
                    error: err,
                });
            }
        }
    };

    // Phase 4 — promotion decision
    let decision = {
        let t = Instant::now();
        let promote_span = tracing::info_span!("phase.promote");
        let d = promote_span.in_scope(|| {
            promotion::decide(
                &config.promotion_rule,
                &config.champion_scores,
                &challenger_scores,
            )
        });
        record_phase("promote", "ok", t.elapsed());
        d
    };
    tracing::info!(decision = decision_label(&decision), "promotion decided");

    // Phase 5 — audit pack + signing
    let (pack, envelope) = {
        let t = Instant::now();
        let audit_span = tracing::info_span!("phase.audit");
        let result = audit_span.in_scope(|| emit_pack(&config, &decision, drift_report.clone()));
        match &result {
            Ok(_) => record_phase("audit", "ok", t.elapsed()),
            Err(_) => record_phase("audit", "failed", t.elapsed()),
        }
        result?
    };
    tracing::info!(digest = %envelope.digest, "audit pack signed");

    let outcome = match decision {
        PromotionDecision::Promote { .. } => {
            record_outcome("promoted");
            LoopOutcome::Promoted {
                decision,
                pack,
                envelope,
            }
        }
        PromotionDecision::Reject { .. } => {
            record_outcome("rejected");
            LoopOutcome::Rejected {
                decision,
                pack,
                envelope,
            }
        }
        PromotionDecision::NeedsReview { .. } => {
            record_outcome("needs_review");
            LoopOutcome::NeedsReview {
                decision,
                pack,
                envelope,
            }
        }
    };
    Ok(outcome)
}

fn record_phase(phase: &'static str, outcome: &'static str, elapsed: std::time::Duration) {
    metrics::counter!(
        "crucible_loop_phases_total",
        "phase" => phase,
        "outcome" => outcome,
    )
    .increment(1);
    metrics::histogram!(
        "crucible_loop_phase_duration_seconds",
        "phase" => phase,
    )
    .record(elapsed.as_secs_f64());
}

fn record_outcome(outcome: &'static str) {
    metrics::counter!("crucible_loop_runs_total", "outcome" => outcome).increment(1);
}

fn emit_pack(
    config: &LoopConfig,
    decision: &PromotionDecision,
    drift_trigger: Option<DriftReport>,
) -> Result<(AuditPack, AuditSignature), LoopError> {
    // The four typed-content fields are sourced from `LoopConfig`,
    // which the caller populates from the registry before invoking
    // `execute_loop`. The loop itself does no I/O — it just plumbs
    // them through into the pack. Empty/None when no registry is
    // wired up.
    let pack = AuditPack {
        schema_version: SCHEMA_VERSION.into(),
        pack_id: config.pack_id.clone(),
        created_at: config.created_at.clone(),
        model_ref: config.model_ref.clone(),
        eval_set_ref: config.eval_set_ref.clone(),
        promotion_decision: decision.clone(),
        drift_trigger,
        data_provenance: config.data_provenance.clone(),
        training_config: config.training_config.clone(),
        promotion_history: config.promotion_history.clone(),
        revert_instructions: config.revert_instructions.clone(),
        extensions: Default::default(),
    };
    audit::validate(&pack)?;
    let envelope = audit::sign(&pack, &config.signing_key_hex)?;
    Ok((pack, envelope))
}

fn decision_label(d: &PromotionDecision) -> &'static str {
    match d {
        PromotionDecision::Promote { .. } => "promote",
        PromotionDecision::Reject { .. } => "reject",
        PromotionDecision::NeedsReview { .. } => "needs-review",
    }
}

// ---------------------------------------------------------------------------
// Tests — mock drivers, no network, no filesystem
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_core::drift::{DriftKind, DriftSignal, SignalSamples};
    use crucible_core::promotion::{MetricScores, MustBeat, MustNotRegress};
    use std::collections::BTreeMap;

    // ---- mocks ----

    struct FixedTrainer(Result<TrainedModel, TrainingDriverError>);

    #[async_trait]
    impl TrainingDriver for FixedTrainer {
        async fn train(&mut self, _run_id: &str) -> Result<TrainedModel, TrainingDriverError> {
            self.0.clone()
        }
    }

    struct FixedEvaluator(Result<ScoreMatrix, EvalDriverError>);

    #[async_trait]
    impl EvalDriver for FixedEvaluator {
        async fn score(&mut self, _m: &TrainedModel) -> Result<ScoreMatrix, EvalDriverError> {
            self.0.clone()
        }
    }

    // ---- fixtures ----

    fn promotion_rule() -> PromotionRule {
        PromotionRule {
            schema_version: SCHEMA_VERSION.into(),
            must_beat_on: vec![MustBeat {
                metric: "categoryExactMatch".into(),
                delta: 0.01,
                confidence: 0.95,
            }],
            must_not_regress_on: vec![MustNotRegress {
                metric: "helpfulness".into(),
                tolerance: 0.2,
            }],
            min_eval_size: 20,
            on_win: promotion::Action::Promote,
            on_lose: promotion::Action::Reject,
        }
    }

    /// 20 paired goldens on categoryExactMatch where challenger beats
    /// champion by +0.05 — plus 20 paired helpfulness goldens where
    /// challenger is within tolerance. Designed to Promote.
    fn champion_and_challenger_clean() -> (ScoreMatrix, ScoreMatrix) {
        let mut champ_inner = BTreeMap::new();
        let mut chall_inner = BTreeMap::new();
        let mut champ_help = BTreeMap::new();
        let mut chall_help = BTreeMap::new();
        for i in 0..20 {
            let gid = format!("g{i:03}");
            let base_cat = 0.80 + (i as f64) * 0.005;
            champ_inner.insert(gid.clone(), base_cat);
            chall_inner.insert(gid.clone(), base_cat + 0.05);
            let base_help = 3.5 + ((i % 3) as f64) * 0.1;
            champ_help.insert(gid.clone(), base_help);
            chall_help.insert(gid, base_help - 0.05);
        }
        let mut champ_outer = BTreeMap::new();
        champ_outer.insert("categoryExactMatch".into(), MetricScores(champ_inner));
        champ_outer.insert("helpfulness".into(), MetricScores(champ_help));
        let mut chall_outer = BTreeMap::new();
        chall_outer.insert("categoryExactMatch".into(), MetricScores(chall_inner));
        chall_outer.insert("helpfulness".into(), MetricScores(chall_help));
        (ScoreMatrix(champ_outer), ScoreMatrix(chall_outer))
    }

    fn drift_doc_with_signal() -> DriftDoc {
        DriftDoc {
            schema_version: SCHEMA_VERSION.into(),
            id: "drift-test".into(),
            name: "test drift".into(),
            description: None,
            signals: vec![DriftSignal {
                id: "sig1".into(),
                kind: DriftKind::NullRate,
                dataset: "test".into(),
                threshold: 0.02,
                window: None,
                cooldown: None,
            }],
        }
    }

    fn samples_with_null_rate(null: u64, non_null: u64) -> DriftSamples {
        let mut outer = BTreeMap::new();
        outer.insert(
            "sig1".into(),
            SignalSamples::NullCounts {
                null_count: null,
                non_null_count: non_null,
            },
        );
        DriftSamples(outer)
    }

    /// Deterministic hex key matching the audit-module fixture; seed
    /// bytes 0..31. Non-production.
    fn signing_key_hex() -> String {
        let mut s = String::with_capacity(64);
        use std::fmt::Write;
        for b in 0u8..32 {
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn base_config(trigger: LoopTrigger, champion: ScoreMatrix) -> LoopConfig {
        LoopConfig {
            run_id: "run-loop-test".into(),
            trigger,
            model_ref: ModelRef {
                name: "test-model".into(),
                base: "test-base".into(),
                version: "v1".into(),
                format: "safetensors".into(),
                adapter: None,
            },
            eval_set_ref: EvalSetRef {
                id: "eval-test".into(),
                version: "1".into(),
            },
            promotion_rule: promotion_rule(),
            champion_scores: champion,
            created_at: "2026-04-24T12:00:00Z".into(),
            pack_id: "pack-loop-test".into(),
            signing_key_hex: signing_key_hex(),
            data_provenance: None,
            training_config: None,
            promotion_history: Vec::new(),
            revert_instructions: None,
        }
    }

    fn trained_ok() -> TrainedModel {
        TrainedModel {
            model_uri: "memory://test/final".into(),
            digest: "sha256:deadbeef".into(),
            total_steps: 5,
        }
    }

    // ---- tests ----

    #[tokio::test]
    async fn no_drift_short_circuits() {
        // Reference null rate 5%, current 6% — within 0.02 threshold.
        let trigger = LoopTrigger::Drift {
            doc: drift_doc_with_signal(),
            reference: samples_with_null_rate(50, 950),
            current: samples_with_null_rate(60, 940),
        };
        let cfg = base_config(trigger, ScoreMatrix::default());
        let mut trainer = FixedTrainer(Ok(trained_ok()));
        let mut evaluator = FixedEvaluator(Ok(ScoreMatrix::default()));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        assert!(matches!(outcome, LoopOutcome::NoDriftDetected { .. }));
    }

    #[tokio::test]
    async fn drift_trip_then_promoted_produces_signed_pack() {
        // Null rate jumps from 5% to 50% — trips the 0.02 threshold.
        let trigger = LoopTrigger::Drift {
            doc: drift_doc_with_signal(),
            reference: samples_with_null_rate(50, 950),
            current: samples_with_null_rate(500, 500),
        };
        let (champion, challenger) = champion_and_challenger_clean();
        let cfg = base_config(trigger, champion);
        let mut trainer = FixedTrainer(Ok(trained_ok()));
        let mut evaluator = FixedEvaluator(Ok(challenger));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        match outcome {
            LoopOutcome::Promoted {
                decision,
                pack,
                envelope,
            } => {
                assert!(matches!(decision, PromotionDecision::Promote { .. }));
                assert!(pack.drift_trigger.is_some());
                audit::verify(&pack, &envelope).expect("signature must verify");
            }
            other => panic!("expected Promoted, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn drift_trip_then_rejected_still_emits_pack() {
        // Tank helpfulness by 0.5 on all goldens — guardrail trip.
        let trigger = LoopTrigger::Drift {
            doc: drift_doc_with_signal(),
            reference: samples_with_null_rate(50, 950),
            current: samples_with_null_rate(500, 500),
        };
        let (champion, mut challenger) = champion_and_challenger_clean();
        for (_, v) in challenger.0.get_mut("helpfulness").unwrap().0.iter_mut() {
            *v -= 0.5;
        }
        let cfg = base_config(trigger, champion);
        let mut trainer = FixedTrainer(Ok(trained_ok()));
        let mut evaluator = FixedEvaluator(Ok(challenger));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        match outcome {
            LoopOutcome::Rejected {
                decision,
                pack,
                envelope,
            } => {
                assert!(matches!(decision, PromotionDecision::Reject { .. }));
                assert!(pack.drift_trigger.is_some());
                audit::verify(&pack, &envelope).expect("rejection pack must still verify");
            }
            other => panic!("expected Rejected, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn training_failure_returns_typed_outcome_no_pack() {
        let trigger = LoopTrigger::Drift {
            doc: drift_doc_with_signal(),
            reference: samples_with_null_rate(50, 950),
            current: samples_with_null_rate(500, 500),
        };
        let cfg = base_config(trigger, ScoreMatrix::default());
        let mut trainer = FixedTrainer(Err(TrainingDriverError {
            reason: "CUDA OOM".into(),
            recoverable: false,
        }));
        let mut evaluator = FixedEvaluator(Ok(ScoreMatrix::default()));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        match outcome {
            LoopOutcome::TrainingFailed {
                error,
                drift_report,
                ..
            } => {
                assert!(error.reason.contains("CUDA OOM"));
                assert!(drift_report.is_some());
            }
            other => panic!("expected TrainingFailed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn eval_failure_returns_typed_outcome_no_pack() {
        let trigger = LoopTrigger::Drift {
            doc: drift_doc_with_signal(),
            reference: samples_with_null_rate(50, 950),
            current: samples_with_null_rate(500, 500),
        };
        let cfg = base_config(trigger, ScoreMatrix::default());
        let mut trainer = FixedTrainer(Ok(trained_ok()));
        let mut evaluator = FixedEvaluator(Err(EvalDriverError {
            reason: "judge model unreachable".into(),
        }));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        match outcome {
            LoopOutcome::EvalFailed { error, trained, .. } => {
                assert!(error.reason.contains("judge"));
                assert_eq!(trained.digest, "sha256:deadbeef");
            }
            other => panic!("expected EvalFailed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn scheduled_trigger_skips_drift_and_still_emits_pack() {
        let (champion, challenger) = champion_and_challenger_clean();
        let cfg = base_config(LoopTrigger::Scheduled, champion);
        let mut trainer = FixedTrainer(Ok(trained_ok()));
        let mut evaluator = FixedEvaluator(Ok(challenger));

        let outcome = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap();
        match outcome {
            LoopOutcome::Promoted { pack, envelope, .. } => {
                assert!(pack.drift_trigger.is_none());
                audit::verify(&pack, &envelope).expect("verify");
            }
            other => panic!("expected Promoted on scheduled run, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn bad_promotion_rule_fails_fast_before_training() {
        let (champion, challenger) = champion_and_challenger_clean();
        let mut cfg = base_config(LoopTrigger::Manual, champion);
        cfg.promotion_rule.must_beat_on.clear(); // empty → invalid

        // Trainer MUST NOT be called — if config validation is broken
        // we'd waste a 3-hour training job before catching the
        // typo. Using a panicking trainer to prove the assertion.
        struct PanicTrainer;
        #[async_trait]
        impl TrainingDriver for PanicTrainer {
            async fn train(&mut self, _: &str) -> Result<TrainedModel, TrainingDriverError> {
                panic!("trainer must not be invoked with invalid config");
            }
        }
        let mut trainer = PanicTrainer;
        let mut evaluator = FixedEvaluator(Ok(challenger));

        let err = execute_loop(cfg, &mut trainer, &mut evaluator)
            .await
            .unwrap_err();
        assert!(matches!(err, LoopError::RuleInvalid(_)));
    }

    #[tokio::test]
    async fn two_identical_runs_produce_byte_identical_packs() {
        // Byte-reproducibility is the load-bearing invariant for
        // regulators comparing archived packs. Same config, same
        // driver responses → same canonical bytes + same ed25519
        // signature (ed25519 is deterministic per RFC 8032).
        let (champion, challenger) = champion_and_challenger_clean();
        let run = || async {
            let trigger = LoopTrigger::Drift {
                doc: drift_doc_with_signal(),
                reference: samples_with_null_rate(50, 950),
                current: samples_with_null_rate(500, 500),
            };
            let cfg = base_config(trigger, champion.clone());
            let mut trainer = FixedTrainer(Ok(trained_ok()));
            let mut evaluator = FixedEvaluator(Ok(challenger.clone()));
            execute_loop(cfg, &mut trainer, &mut evaluator)
                .await
                .unwrap()
        };

        let a = run().await;
        let b = run().await;

        let (pack_a, env_a) = match a {
            LoopOutcome::Promoted { pack, envelope, .. } => (pack, envelope),
            other => panic!("first run: {other:?}"),
        };
        let (pack_b, env_b) = match b {
            LoopOutcome::Promoted { pack, envelope, .. } => (pack, envelope),
            other => panic!("second run: {other:?}"),
        };

        assert_eq!(
            pack_a.to_canonical_json().unwrap(),
            pack_b.to_canonical_json().unwrap(),
            "canonical pack bytes must match across identical runs"
        );
        assert_eq!(env_a, env_b, "signature envelopes must match too");
    }
}
