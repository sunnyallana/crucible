//! Core domain types for Crucible.
//!
//! This crate defines the shapes that every other Crucible component
//! agrees on: pipeline documents, eval sets, promotion rules, audit
//! packs. No I/O, no async, no HTTP — just serializable types, their
//! invariants, and the validation that enforces them.
//!
//! # Phase 0 scope
//!
//! Only the primary `Pipeline` document shape is modeled here today.
//! `EvalSet`, `PromotionRule`, `DriftSignal`, `AuditPack` — the types
//! that carry the USP — land in Phases 2, 4, and 6 respectively per
//! `PLAN.md`. The stubs below are deliberately minimal: enough to
//! parse the example in `examples/support.crucible.yaml` and validate
//! its topology.
//!
//! # Document format
//!
//! Canonical on-disk format is YAML — ML teams write these by hand
//! more often than we'd like, and YAML is kinder than JSON for that.
//! JSON round-trips through the same types for machine consumers.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod audit;
pub mod drift;
pub mod eval;
pub mod pipeline;
pub mod promotion;
pub mod validation;

pub use audit::{
    AdapterSpec, AuditError, AuditPack, AuditSignature, AuditValidationError, DataProvenance,
    DatasetRef, EvalSetRef, ModelRef, PromotionRecord, RevertInstructions, TrainingConfig,
};
pub use drift::{
    DriftDoc, DriftKind, DriftMathError, DriftReport, DriftSamples, DriftScore, DriftSignal,
    DriftValidationError, SignalSamples, TripOutcome,
};
pub use eval::{EvalSet, EvalValidationError, Golden, Metric};
pub use pipeline::{Edge, Node, Parameter, Pipeline, PortRef, Position, Trigger};
pub use promotion::{
    Action, CheckKind, CheckOutcome, MetricScores, MustBeat, MustNotRegress, PromotionDecision,
    PromotionRule, PromotionValidationError, Reason, ScoreMatrix,
};
pub use validation::{validate, ValidationError};

/// On-disk schema version this crate can read and write.
///
/// Bumped when the document shape changes in a backward-incompatible
/// way. A parser must reject documents whose `schemaVersion` doesn't
/// match this string — drift here is load-bearing for reproducibility.
pub const SCHEMA_VERSION: &str = "1.0";
