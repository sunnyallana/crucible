//! Drift documents — the `.drift.yaml` shape — plus the three math
//! kernels that the Phase 4 drift engine fires into.
//!
//! # Why this module exists
//!
//! Detecting that a deployed model has started seeing different data
//! is the second USP claim (see `PLAN.md` §2, §9, §14 Phase 4). The
//! classical monitoring stack (PSI on tabular features) doesn't cover
//! free-text workloads, so Crucible ships four primitives:
//!
//! * **Embedding MMD** — `mmd_rbf`. Maximum Mean Discrepancy with a
//!   Gaussian RBF kernel, unbiased V-statistic estimator. Input: two
//!   sets of same-dim embedding vectors (reference window + current
//!   window). Detects distributional shift in continuous, high-dim
//!   spaces where PSI's binning falls apart.
//! * **Eval-score PSI** — `psi`. Population Stability Index over two
//!   1-D samples (e.g. per-golden eval scores before vs after).
//!   Equal-width bins anchored on the reference range, with
//!   ε-smoothing so zero bins don't blow up the log.
//! * **Null rate** — `null_rate`. The simplest of the three: rate
//!   delta between the reference and current windows. Surfaces silent
//!   pipeline breakage — a schema change upstream or a new parser
//!   quietly dropping fields — that the richer signals miss.
//! * **Feedback score** — implemented inline in `compute_feedback`. Mean
//!   positive-feedback fraction over `{positive, negative}` counts.
//!   Returns `reference_mean − current_mean` so threshold remains an
//!   upper bound (consistent invariant: trip when `value > threshold`).
//!   Surfaces business-signal drops that the distribution-distance
//!   primitives can't see.
//!
//! Streaming wrappers — sliding windows, cooldown enforcement, time
//! eviction — live in [`streaming`].
//!
//! # What's not here (by design)
//!
//! Retrain policy lives in `crucible-loop` (Phase 5). The `.drift.yaml`
//! schema carries `window` / `cooldown` strings through as opaque text
//! at the document layer; the streaming submodule has its own
//! [`streaming::WindowSpec`] parser for the runtime.
//!
//! # Trip semantics
//!
//! Every kernel produces a value where "more drift" = higher value
//! and a signal **trips** when `value > threshold`. The
//! polarity-inverted case (feedback dropping is bad) is handled
//! inside `compute_feedback` by returning `reference_mean −
//! current_mean` — the math kernel performs the sign flip so the
//! "always upper bound" invariant holds for every signal kind.

use std::collections::{BTreeMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SCHEMA_VERSION;

pub mod streaming;

/// Smoothing constant added to PSI proportions before the log so zero
/// bins don't produce `-inf`. Small enough that non-empty bins are
/// effectively unchanged; large enough that a totally empty bin
/// contributes a bounded, finite amount to the sum.
const PSI_EPSILON: f64 = 1e-6;

// ---------------------------------------------------------------------------
// Document types
// ---------------------------------------------------------------------------

/// A drift document — the `.drift.yaml` shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[schemars(
    title = "DriftDoc",
    description = "A Crucible drift document (.drift.yaml) — declared signals + thresholds"
)]
pub struct DriftDoc {
    /// Document schema version. Must equal [`crate::SCHEMA_VERSION`].
    pub schema_version: String,

    /// Stable unique id — typically a UUID.
    pub id: String,

    /// Human-facing name.
    pub name: String,

    /// Optional long description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// Declared signals. Order is preserved for reproducible reports.
    pub signals: Vec<DriftSignal>,
}

/// One declared drift signal.
///
/// `window` and `cooldown` are carried through as opaque duration
/// strings (e.g. `"7d"`, `"24h"`). This crate doesn't parse them —
/// `crucible-loop` will when streaming lands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DriftSignal {
    /// Stable signal id. Used as the key when looking up samples in
    /// [`DriftSamples`].
    pub id: String,

    /// The signal kind (which kernel to run).
    #[serde(flatten)]
    pub kind: DriftKind,

    /// Reference dataset id — carried through for the orchestrator.
    /// Not used by [`evaluate`]; the caller supplies the actual
    /// samples via [`DriftSamples`].
    pub dataset: String,

    /// Trip threshold. Signal values strictly greater than this are
    /// counted as tripped.
    pub threshold: f64,

    /// Rolling window, opaque string (e.g. `"7d"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,

    /// Minimum gap between two consecutive fires, opaque string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown: Option<String>,
}

/// Which kernel to run. Variants carry their own parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DriftKind {
    /// Embedding MMD with a Gaussian RBF kernel. If `bandwidth` is
    /// omitted the median heuristic is used.
    EmbeddingMmd {
        /// RBF bandwidth σ — kernel is `exp(-||x-y||² / (2·σ²))`.
        /// `None` triggers the median heuristic.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bandwidth: Option<f64>,
    },

    /// Population Stability Index over scalar scores. `bins` buckets
    /// of equal width are placed across the reference range.
    EvalScorePsi {
        /// Number of buckets — must be ≥ 2.
        bins: usize,
    },

    /// Null-rate delta. Samples are `{ nonNullCount, nullCount }`
    /// pairs; value is `current_rate − reference_rate`.
    NullRate,

    /// User-feedback aggregate — trip when feedback **drops** by more
    /// than `threshold` from the reference window. Samples are
    /// `{ positive, negative }` counts; value is
    /// `reference_mean − current_mean` (so threshold stays an upper
    /// bound, preserving the invariant that all signals trip when
    /// `value > threshold`). Means are `positive / (positive + negative)`.
    FeedbackScore,
}

// ---------------------------------------------------------------------------
// Sample inputs
// ---------------------------------------------------------------------------

/// Samples for a single signal. Each variant pairs with a [`DriftKind`].
///
/// The `kind` discriminator in JSON keeps authoring explicit — makes
/// "I wired up MMD samples to a PSI signal" a parse-time reject rather
/// than a silent numerical garbage bug.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum SignalSamples {
    /// Embedding vectors for MMD. All rows must share a dimension.
    EmbeddingVectors {
        /// n × d matrix as a row-major `Vec<Vec<f64>>`.
        vectors: Vec<Vec<f64>>,
    },

    /// Scalar values for PSI.
    Scalars {
        /// Flat series of scores.
        values: Vec<f64>,
    },

    /// Counts for null-rate.
    NullCounts {
        /// Observations that were present.
        non_null_count: u64,
        /// Observations that were null / missing.
        null_count: u64,
    },

    /// Counts for the `FeedbackScore` aggregate. `positive` is the
    /// thumbs-up count (or whatever the host calls "good"), `negative`
    /// is its opposite.
    FeedbackCounts {
        /// Positive-feedback count (thumbs up, ≥4-star, "helpful", etc.).
        positive: u64,
        /// Negative-feedback count (thumbs down, ≤2-star, "unhelpful", etc.).
        negative: u64,
    },
}

/// Full sample set handed to [`evaluate`]. Keys match `DriftSignal::id`.
///
/// `#[serde(transparent)]` lets the JSON fixture be
/// `{ "signal_id": { "kind": "...", ... }, ... }`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct DriftSamples(pub BTreeMap<String, SignalSamples>);

impl DriftSamples {
    /// Parse a drift-samples bundle from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// A full evaluation of a [`DriftDoc`] against a pair of sample sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DriftReport {
    /// Per-signal scores, in `DriftDoc::signals` order.
    pub scores: Vec<DriftScore>,

    /// `true` if any signal tripped.
    pub tripped: bool,

    /// `true` if any signal couldn't be computed and no hard trip
    /// dominated. Hard trips win the overall decision because evidence
    /// of drift beats absence of evidence elsewhere, same fold as the
    /// promotion evaluator's Reject-over-NeedsReview.
    pub insufficient: bool,
}

/// One signal's evaluation. Structured (not a flat string) so the
/// audit-pack generator and the CLI render it without re-parsing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DriftScore {
    /// Signal id from the DriftDoc.
    pub signal_id: String,
    /// Short human label of the kind (e.g. `"embeddingMmd"`).
    pub kind_label: String,
    /// Computed value, or `None` when inputs were insufficient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Threshold carried through from the DriftSignal.
    pub threshold: f64,
    /// Outcome of the check.
    pub outcome: TripOutcome,
    /// Pre-formatted sentence for CLI output and audit packs.
    pub detail: String,
}

/// Per-signal outcome.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum TripOutcome {
    /// Signal computed, value ≤ threshold.
    Ok,
    /// Signal computed, value > threshold.
    Tripped,
    /// Signal couldn't be computed (missing samples, wrong kind,
    /// math precondition failure).
    Insufficient,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Math-kernel preconditions that failed. `evaluate` folds these into
/// `TripOutcome::Insufficient` rather than surfacing them up; direct
/// callers of the kernel functions see the typed error.
#[derive(Debug, Error, PartialEq)]
pub enum DriftMathError {
    /// One of the sample sets is empty or too small for the kernel.
    #[error("not enough samples: {side} has {n}, need ≥ {min}")]
    TooFewSamples {
        /// `"reference"` or `"current"`.
        side: &'static str,
        /// Count seen.
        n: usize,
        /// Minimum required.
        min: usize,
    },

    /// Embedding vectors have non-uniform dimension.
    #[error("embedding dimension mismatch: {where_}: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Location of the mismatch (e.g. `"reference row 3"`).
        where_: String,
        /// Expected dimension.
        expected: usize,
        /// Dimension actually seen.
        got: usize,
    },

    /// `bins` < 2 for PSI.
    #[error("PSI requires bins ≥ 2, got {bins}")]
    BinsTooSmall {
        /// Value supplied.
        bins: usize,
    },

    /// Reference distribution has zero range — PSI bin width would be
    /// zero. Distinct from the `bins` check; the caller's choice of
    /// signal doesn't fit this reference window.
    #[error("PSI reference has zero range (min == max)")]
    ZeroRange,

    /// Sample kind at a given signal id doesn't match the signal's
    /// declared kind.
    #[error("signal {signal:?} expects {expected} samples, got {got}")]
    KindMismatch {
        /// Signal id.
        signal: String,
        /// Kind string that was expected.
        expected: &'static str,
        /// Kind string actually supplied.
        got: &'static str,
    },

    /// Samples for a signal weren't supplied at all on one side.
    #[error("signal {signal:?}: missing samples for {side}")]
    MissingSamples {
        /// Signal id.
        signal: String,
        /// `"reference"` or `"current"`.
        side: &'static str,
    },

    /// Bandwidth (user-supplied or median-heuristic) is non-finite or
    /// non-positive.
    #[error("bandwidth must be finite and > 0, got {bandwidth}")]
    BadBandwidth {
        /// The offending value.
        bandwidth: f64,
    },
}

/// Document-validation errors.
#[derive(Debug, Error, PartialEq)]
pub enum DriftValidationError {
    /// Document declared a schema version this build can't read.
    #[error("schemaVersion {found:?} is not supported (this build reads {expected:?})")]
    SchemaVersion {
        /// Version from the document.
        found: String,
        /// Version this build supports.
        expected: &'static str,
    },

    /// Document has zero signals.
    #[error("drift document has no signals")]
    NoSignals,

    /// Two or more signals share an id.
    #[error("duplicate signal id {id:?}")]
    DuplicateSignalId {
        /// The clashing id.
        id: String,
    },

    /// A signal declared an empty id.
    #[error("signal has empty id")]
    EmptyId,

    /// A signal has a non-finite or negative threshold.
    #[error("signal {id:?}: threshold must be finite and ≥ 0, got {threshold}")]
    BadThreshold {
        /// Signal id.
        id: String,
        /// Value seen.
        threshold: f64,
    },

    /// A PSI signal declared `bins < 2`.
    #[error("signal {id:?}: PSI bins must be ≥ 2, got {bins}")]
    BadBins {
        /// Signal id.
        id: String,
        /// Value seen.
        bins: usize,
    },

    /// An MMD signal declared a non-positive / non-finite bandwidth.
    #[error("signal {id:?}: bandwidth must be finite and > 0, got {bandwidth}")]
    BadBandwidth {
        /// Signal id.
        id: String,
        /// Value seen.
        bandwidth: f64,
    },
}

// ---------------------------------------------------------------------------
// Parse helpers
// ---------------------------------------------------------------------------

impl DriftDoc {
    /// Parse a drift document from a YAML string.
    pub fn from_yaml(yaml: &str) -> Result<Self, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    /// Serialize a drift document to a YAML string.
    pub fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Validate a drift document's shape.
pub fn validate(doc: &DriftDoc) -> Result<(), DriftValidationError> {
    if doc.schema_version != SCHEMA_VERSION {
        return Err(DriftValidationError::SchemaVersion {
            found: doc.schema_version.clone(),
            expected: SCHEMA_VERSION,
        });
    }
    if doc.signals.is_empty() {
        return Err(DriftValidationError::NoSignals);
    }

    let mut seen = HashSet::with_capacity(doc.signals.len());
    for s in &doc.signals {
        if s.id.is_empty() {
            return Err(DriftValidationError::EmptyId);
        }
        if !seen.insert(s.id.as_str()) {
            return Err(DriftValidationError::DuplicateSignalId { id: s.id.clone() });
        }
        if !s.threshold.is_finite() || s.threshold < 0.0 {
            return Err(DriftValidationError::BadThreshold {
                id: s.id.clone(),
                threshold: s.threshold,
            });
        }
        match &s.kind {
            DriftKind::EvalScorePsi { bins } => {
                if *bins < 2 {
                    return Err(DriftValidationError::BadBins {
                        id: s.id.clone(),
                        bins: *bins,
                    });
                }
            }
            DriftKind::EmbeddingMmd { bandwidth: Some(b) } => {
                if !b.is_finite() || *b <= 0.0 {
                    return Err(DriftValidationError::BadBandwidth {
                        id: s.id.clone(),
                        bandwidth: *b,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

/// Run every signal declared in `doc` over the paired sample sets and
/// collect the results. Hard trips win the overall outcome; insufficient
/// only surfaces when nothing tripped.
pub fn evaluate(doc: &DriftDoc, reference: &DriftSamples, current: &DriftSamples) -> DriftReport {
    let mut scores = Vec::with_capacity(doc.signals.len());
    let mut any_tripped = false;
    let mut any_insufficient = false;

    for signal in &doc.signals {
        let score = eval_signal(signal, reference, current);
        // Emit per-signal observability. Gauge for the most-recent
        // computed value (None → skip; can't represent "missing" on a
        // gauge cleanly without a separate up-style series).
        if let Some(value) = score.value {
            metrics::gauge!(
                "crucible_drift_signal_value",
                "signal" => signal.id.clone(),
                "kind" => score.kind_label.clone(),
            )
            .set(value);
        }
        if matches!(score.outcome, TripOutcome::Tripped) {
            metrics::counter!(
                "crucible_drift_signal_trips_total",
                "signal" => signal.id.clone(),
                "kind" => score.kind_label.clone(),
            )
            .increment(1);
        }
        match score.outcome {
            TripOutcome::Tripped => any_tripped = true,
            TripOutcome::Insufficient => any_insufficient = true,
            TripOutcome::Ok => {}
        }
        scores.push(score);
    }

    let outcome_label = if any_tripped {
        "tripped"
    } else if any_insufficient {
        "insufficient"
    } else {
        "ok"
    };
    metrics::counter!("crucible_drift_evaluations_total", "outcome" => outcome_label).increment(1);

    DriftReport {
        scores,
        tripped: any_tripped,
        // Mask insufficient-only when a trip also occurred — keeps the
        // top-level report unambiguous for audit readers.
        insufficient: any_insufficient && !any_tripped,
    }
}

fn eval_signal(
    signal: &DriftSignal,
    reference: &DriftSamples,
    current: &DriftSamples,
) -> DriftScore {
    let kind_label = kind_label(&signal.kind);
    let sig_id = signal.id.clone();

    let ref_samples = match reference.0.get(&signal.id) {
        Some(s) => s,
        None => return insufficient(&sig_id, &kind_label, signal.threshold, "reference samples"),
    };
    let cur_samples = match current.0.get(&signal.id) {
        Some(s) => s,
        None => return insufficient(&sig_id, &kind_label, signal.threshold, "current samples"),
    };

    let computed = match &signal.kind {
        DriftKind::EmbeddingMmd { bandwidth } => {
            compute_mmd(&sig_id, ref_samples, cur_samples, *bandwidth)
        }
        DriftKind::EvalScorePsi { bins } => compute_psi(&sig_id, ref_samples, cur_samples, *bins),
        DriftKind::NullRate => compute_null_rate(&sig_id, ref_samples, cur_samples),
        DriftKind::FeedbackScore => compute_feedback(&sig_id, ref_samples, cur_samples),
    };

    match computed {
        Err(err) => DriftScore {
            signal_id: sig_id.clone(),
            kind_label,
            value: None,
            threshold: signal.threshold,
            outcome: TripOutcome::Insufficient,
            detail: format!("{sig_id}: {err}"),
        },
        Ok(value) => {
            let tripped = value > signal.threshold;
            DriftScore {
                signal_id: sig_id.clone(),
                kind_label: kind_label.clone(),
                value: Some(value),
                threshold: signal.threshold,
                outcome: if tripped {
                    TripOutcome::Tripped
                } else {
                    TripOutcome::Ok
                },
                detail: format!(
                    "{sig_id} ({kind_label}): value {value:.4} {} threshold {:.4}",
                    if tripped { ">" } else { "≤" },
                    signal.threshold
                ),
            }
        }
    }
}

fn insufficient(sig_id: &str, kind_label: &str, threshold: f64, what: &str) -> DriftScore {
    DriftScore {
        signal_id: sig_id.to_string(),
        kind_label: kind_label.to_string(),
        value: None,
        threshold,
        outcome: TripOutcome::Insufficient,
        detail: format!("{sig_id}: missing {what}"),
    }
}

fn kind_label(kind: &DriftKind) -> String {
    match kind {
        DriftKind::EmbeddingMmd { .. } => "embeddingMmd".into(),
        DriftKind::EvalScorePsi { .. } => "evalScorePsi".into(),
        DriftKind::NullRate => "nullRate".into(),
        DriftKind::FeedbackScore => "feedbackScore".into(),
    }
}

fn compute_mmd(
    sig_id: &str,
    reference: &SignalSamples,
    current: &SignalSamples,
    bandwidth: Option<f64>,
) -> Result<f64, DriftMathError> {
    let (r, c) = match (reference, current) {
        (
            SignalSamples::EmbeddingVectors { vectors: rv },
            SignalSamples::EmbeddingVectors { vectors: cv },
        ) => (rv.as_slice(), cv.as_slice()),
        (r, c) => {
            return Err(DriftMathError::KindMismatch {
                signal: sig_id.to_string(),
                expected: "embeddingVectors",
                got: samples_label(r).max_label(samples_label(c)),
            });
        }
    };
    mmd_rbf(r, c, bandwidth)
}

fn compute_psi(
    sig_id: &str,
    reference: &SignalSamples,
    current: &SignalSamples,
    bins: usize,
) -> Result<f64, DriftMathError> {
    let (r, c) = match (reference, current) {
        (SignalSamples::Scalars { values: rv }, SignalSamples::Scalars { values: cv }) => {
            (rv.as_slice(), cv.as_slice())
        }
        (r, c) => {
            return Err(DriftMathError::KindMismatch {
                signal: sig_id.to_string(),
                expected: "scalars",
                got: samples_label(r).max_label(samples_label(c)),
            });
        }
    };
    psi(r, c, bins)
}

fn compute_null_rate(
    sig_id: &str,
    reference: &SignalSamples,
    current: &SignalSamples,
) -> Result<f64, DriftMathError> {
    let (r, c) = match (reference, current) {
        (
            SignalSamples::NullCounts {
                non_null_count: rn,
                null_count: ru,
            },
            SignalSamples::NullCounts {
                non_null_count: cn,
                null_count: cu,
            },
        ) => ((*rn, *ru), (*cn, *cu)),
        (r, c) => {
            return Err(DriftMathError::KindMismatch {
                signal: sig_id.to_string(),
                expected: "nullCounts",
                got: samples_label(r).max_label(samples_label(c)),
            });
        }
    };
    let ref_rate = null_rate(r.1, r.0);
    let cur_rate = null_rate(c.1, c.0);
    Ok(cur_rate - ref_rate)
}

fn compute_feedback(
    sig_id: &str,
    reference: &SignalSamples,
    current: &SignalSamples,
) -> Result<f64, DriftMathError> {
    let (r, c) = match (reference, current) {
        (
            SignalSamples::FeedbackCounts {
                positive: rp,
                negative: rn,
            },
            SignalSamples::FeedbackCounts {
                positive: cp,
                negative: cn,
            },
        ) => ((*rp, *rn), (*cp, *cn)),
        (r, c) => {
            return Err(DriftMathError::KindMismatch {
                signal: sig_id.to_string(),
                expected: "feedbackCounts",
                got: samples_label(r).max_label(samples_label(c)),
            });
        }
    };
    if r.0 + r.1 == 0 {
        return Err(DriftMathError::TooFewSamples {
            side: "reference",
            n: 0,
            min: 1,
        });
    }
    if c.0 + c.1 == 0 {
        return Err(DriftMathError::TooFewSamples {
            side: "current",
            n: 0,
            min: 1,
        });
    }
    let ref_mean = r.0 as f64 / (r.0 + r.1) as f64;
    let cur_mean = c.0 as f64 / (c.0 + c.1) as f64;
    // Returns drop magnitude — positive when feedback got worse, so
    // threshold > 0 represents an upper bound. Preserves the
    // "trip when value > threshold" invariant the rest of the engine
    // assumes.
    Ok(ref_mean - cur_mean)
}

/// Tiny helper type — carries a `&'static str` label and lets callers
/// pick "the one that's not what we expected" when both sides mismatch.
/// Keeps `KindMismatch` readable without switching to `String`.
#[derive(Copy, Clone)]
struct SamplesLabel(&'static str);
impl SamplesLabel {
    fn max_label(self, other: SamplesLabel) -> &'static str {
        // Prefer a label that actually differs from what we expected.
        // In practice both sides usually mismatch the same way; we
        // just need a sensible string.
        if self.0.len() >= other.0.len() {
            self.0
        } else {
            other.0
        }
    }
}

fn samples_label(s: &SignalSamples) -> SamplesLabel {
    SamplesLabel(match s {
        SignalSamples::EmbeddingVectors { .. } => "embeddingVectors",
        SignalSamples::Scalars { .. } => "scalars",
        SignalSamples::NullCounts { .. } => "nullCounts",
        SignalSamples::FeedbackCounts { .. } => "feedbackCounts",
    })
}

// ---------------------------------------------------------------------------
// Math kernels — pure, no I/O
// ---------------------------------------------------------------------------

/// Unbiased MMD² estimator between two samples under a Gaussian RBF
/// kernel.
///
/// ```text
/// MMD²(X, Y) = 1/(n(n-1)) · Σ_{i≠j} k(x_i, x_j)
///            + 1/(m(m-1)) · Σ_{i≠j} k(y_i, y_j)
///            − 2/(nm)    · Σ_{i,j} k(x_i, y_j)
/// ```
///
/// with `k(a, b) = exp(-‖a-b‖² / (2σ²))`.
///
/// If `bandwidth` is `None`, σ is picked via the median heuristic:
/// `σ = sqrt(median(pairwise_sq_dists_over_X∪Y) / 2)`. When the
/// pooled median is zero (every point is identical) the kernel
/// returns 0 — there's no meaningful distance.
///
/// Complexity is O((n+m)²). Fine for typical drift windows
/// (hundreds to a few thousand vectors); subsample upstream for
/// huge windows.
pub fn mmd_rbf(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    bandwidth: Option<f64>,
) -> Result<f64, DriftMathError> {
    let n = x.len();
    let m = y.len();
    if n < 2 {
        return Err(DriftMathError::TooFewSamples {
            side: "reference",
            n,
            min: 2,
        });
    }
    if m < 2 {
        return Err(DriftMathError::TooFewSamples {
            side: "current",
            n: m,
            min: 2,
        });
    }

    let dim = x[0].len();
    for (i, row) in x.iter().enumerate() {
        if row.len() != dim {
            return Err(DriftMathError::DimensionMismatch {
                where_: format!("reference row {i}"),
                expected: dim,
                got: row.len(),
            });
        }
    }
    for (i, row) in y.iter().enumerate() {
        if row.len() != dim {
            return Err(DriftMathError::DimensionMismatch {
                where_: format!("current row {i}"),
                expected: dim,
                got: row.len(),
            });
        }
    }

    let sigma = match bandwidth {
        Some(b) => {
            if !b.is_finite() || b <= 0.0 {
                return Err(DriftMathError::BadBandwidth { bandwidth: b });
            }
            b
        }
        None => {
            let median_sq = median_pairwise_sq_dist(x, y);
            if median_sq <= 0.0 {
                // All pooled points are identical — the distribution
                // under either of the two kernels is a delta at the
                // same point. MMD is 0 by construction.
                return Ok(0.0);
            }
            (median_sq / 2.0).sqrt()
        }
    };

    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let k = |a: &[f64], b: &[f64]| -> f64 {
        let mut d = 0.0;
        for (ai, bi) in a.iter().zip(b.iter()) {
            let diff = ai - bi;
            d += diff * diff;
        }
        (-d * inv_2s2).exp()
    };

    let mut sum_xx = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            sum_xx += k(&x[i], &x[j]);
        }
    }
    let mut sum_yy = 0.0;
    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            sum_yy += k(&y[i], &y[j]);
        }
    }
    let mut sum_xy = 0.0;
    for xi in x.iter() {
        for yj in y.iter() {
            sum_xy += k(xi, yj);
        }
    }

    let term_xx = sum_xx / (n as f64 * (n as f64 - 1.0));
    let term_yy = sum_yy / (m as f64 * (m as f64 - 1.0));
    let term_xy = 2.0 * sum_xy / (n as f64 * m as f64);
    // Unbiased estimator can be slightly negative in small samples;
    // clamp at 0 for reporting so downstream thresholds compare
    // monotonically.
    Ok((term_xx + term_yy - term_xy).max(0.0))
}

/// Population Stability Index between two scalar samples.
///
/// ```text
/// PSI = Σ_i (p_i − q_i) · ln((p_i + ε) / (q_i + ε))
/// ```
///
/// Bins are equal-width across the reference range
/// `[min(reference), max(reference)]`. Values in `current` outside
/// that range land in the first / last bin so edge outliers aren't
/// silently dropped. ε = 1e-6 smooths the log so empty bins don't
/// blow up.
///
/// Rule-of-thumb thresholds: <0.1 stable, 0.1–0.25 moderate, >0.25
/// significant.
pub fn psi(reference: &[f64], current: &[f64], bins: usize) -> Result<f64, DriftMathError> {
    if bins < 2 {
        return Err(DriftMathError::BinsTooSmall { bins });
    }
    if reference.is_empty() {
        return Err(DriftMathError::TooFewSamples {
            side: "reference",
            n: 0,
            min: 1,
        });
    }
    if current.is_empty() {
        return Err(DriftMathError::TooFewSamples {
            side: "current",
            n: 0,
            min: 1,
        });
    }

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in reference {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    // Reference is non-empty (checked above) and NaN values would have
    // failed both the < and > comparisons, so they don't propagate into
    // lo/hi — lo/hi are always finite here and `hi <= lo` catches the
    // zero-range case cleanly.
    if hi <= lo {
        return Err(DriftMathError::ZeroRange);
    }

    let width = (hi - lo) / bins as f64;
    let bucket = |v: f64| -> usize {
        if v <= lo {
            return 0;
        }
        if v >= hi {
            return bins - 1;
        }
        let idx = ((v - lo) / width).floor() as usize;
        idx.min(bins - 1)
    };

    let mut ref_counts = vec![0_u64; bins];
    let mut cur_counts = vec![0_u64; bins];
    for &v in reference {
        ref_counts[bucket(v)] += 1;
    }
    for &v in current {
        cur_counts[bucket(v)] += 1;
    }

    let ref_n = reference.len() as f64;
    let cur_n = current.len() as f64;
    let mut total = 0.0;
    for i in 0..bins {
        let p = ref_counts[i] as f64 / ref_n;
        let q = cur_counts[i] as f64 / cur_n;
        let adj_p = p + PSI_EPSILON;
        let adj_q = q + PSI_EPSILON;
        total += (p - q) * (adj_p / adj_q).ln();
    }
    Ok(total)
}

/// Null rate — the proportion of `null_count` over the total.
///
/// Returns 0.0 when the total is zero rather than NaN; an empty
/// window is a "we saw nothing" result, not a "math error" one.
pub fn null_rate(null_count: u64, non_null_count: u64) -> f64 {
    let total = null_count + non_null_count;
    if total == 0 {
        return 0.0;
    }
    null_count as f64 / total as f64
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

/// Median of pairwise squared distances over the pooled samples
/// `X ∪ Y`. Used for the MMD bandwidth heuristic.
fn median_pairwise_sq_dist(x: &[Vec<f64>], y: &[Vec<f64>]) -> f64 {
    let pool: Vec<&Vec<f64>> = x.iter().chain(y.iter()).collect();
    let n = pool.len();
    if n < 2 {
        return 0.0;
    }
    let mut dists: Vec<f64> = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d = 0.0;
            for (a, b) in pool[i].iter().zip(pool[j].iter()) {
                let diff = a - b;
                d += diff * diff;
            }
            dists.push(d);
        }
    }
    // Partial-order sort: NaN inputs would produce NaN distances, and
    // partial_cmp returns None on NaN. Treating those as Equal keeps
    // the sort total. In practice the evaluator upstream is supposed
    // to reject non-finite embeddings.
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = dists.len() / 2;
    if dists.len().is_multiple_of(2) {
        0.5 * (dists[mid - 1] + dists[mid])
    } else {
        dists[mid]
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- mmd_rbf ----

    #[test]
    fn mmd_zero_for_identical_samples() {
        // Two copies of the same 10-point sample should score near 0
        // under the unbiased estimator.
        let xs: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64, (i * 2) as f64]).collect();
        let ys = xs.clone();
        let v = mmd_rbf(&xs, &ys, None).unwrap();
        assert!(v.abs() < 1e-6, "expected ≈0, got {v}");
    }

    #[test]
    fn mmd_positive_for_shifted_samples() {
        // Shift Y by a large vector — MMD should be well above 0.
        let xs: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64, 0.0]).collect();
        let ys: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64 + 50.0, 0.0]).collect();
        let v = mmd_rbf(&xs, &ys, None).unwrap();
        assert!(v > 0.1, "expected >0.1, got {v}");
    }

    #[test]
    fn mmd_rejects_tiny_samples() {
        let xs = vec![vec![0.0, 0.0]];
        let ys = vec![vec![1.0, 1.0], vec![2.0, 2.0]];
        assert!(matches!(
            mmd_rbf(&xs, &ys, None),
            Err(DriftMathError::TooFewSamples {
                side: "reference",
                ..
            })
        ));
    }

    #[test]
    fn mmd_rejects_dimension_mismatch() {
        let xs = vec![vec![0.0, 0.0], vec![1.0, 1.0, 1.0]];
        let ys = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        assert!(matches!(
            mmd_rbf(&xs, &ys, None),
            Err(DriftMathError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn mmd_rejects_bad_bandwidth() {
        let xs = vec![vec![0.0], vec![1.0]];
        let ys = vec![vec![0.0], vec![1.0]];
        assert!(matches!(
            mmd_rbf(&xs, &ys, Some(0.0)),
            Err(DriftMathError::BadBandwidth { .. })
        ));
        assert!(matches!(
            mmd_rbf(&xs, &ys, Some(f64::NAN)),
            Err(DriftMathError::BadBandwidth { .. })
        ));
    }

    // ---- psi ----

    #[test]
    fn psi_zero_for_identical_distributions() {
        let r: Vec<f64> = (0..100).map(|i| i as f64 / 100.0).collect();
        let c = r.clone();
        let v = psi(&r, &c, 10).unwrap();
        assert!(v.abs() < 1e-6, "expected ≈0, got {v}");
    }

    #[test]
    fn psi_positive_for_shifted_distributions() {
        let r: Vec<f64> = (0..200).map(|i| i as f64 / 200.0).collect();
        // Everything in `c` lands in the top half → big PSI.
        let c: Vec<f64> = (100..200).map(|i| i as f64 / 200.0).collect();
        let v = psi(&r, &c, 10).unwrap();
        assert!(v > 0.5, "expected >0.5, got {v}");
    }

    #[test]
    fn psi_rejects_too_few_bins() {
        let r = vec![0.0, 1.0];
        let c = vec![0.0, 1.0];
        assert!(matches!(
            psi(&r, &c, 1),
            Err(DriftMathError::BinsTooSmall { bins: 1 })
        ));
    }

    #[test]
    fn psi_rejects_zero_range() {
        let r = vec![0.5, 0.5, 0.5];
        let c = vec![0.2, 0.8];
        assert!(matches!(psi(&r, &c, 5), Err(DriftMathError::ZeroRange)));
    }

    #[test]
    fn psi_handles_current_outside_reference_range() {
        // All of `current` is above the reference max; all should fall
        // into the top bin.
        let r: Vec<f64> = (0..50).map(|i| i as f64 / 100.0).collect(); // 0..0.49
        let c: Vec<f64> = (50..100).map(|i| i as f64 / 100.0).collect(); // 0.50..0.99
        let v = psi(&r, &c, 5).unwrap();
        assert!(v > 1.0, "expected large PSI, got {v}");
    }

    // ---- feedback_score ----

    #[test]
    fn feedback_drop_is_positive_value() {
        // Reference 90% positive, current 70% positive → 0.20 drop.
        let r = SignalSamples::FeedbackCounts {
            positive: 90,
            negative: 10,
        };
        let c = SignalSamples::FeedbackCounts {
            positive: 70,
            negative: 30,
        };
        let v = compute_feedback("fb", &r, &c).unwrap();
        assert!((v - 0.20).abs() < 1e-9);
    }

    #[test]
    fn feedback_improvement_is_negative_value() {
        // Reference 70%, current 90% — feedback got better, "value"
        // is negative so threshold > 0 never trips.
        let r = SignalSamples::FeedbackCounts {
            positive: 70,
            negative: 30,
        };
        let c = SignalSamples::FeedbackCounts {
            positive: 90,
            negative: 10,
        };
        let v = compute_feedback("fb", &r, &c).unwrap();
        assert!((v + 0.20).abs() < 1e-9);
    }

    #[test]
    fn feedback_zero_counts_is_too_few_samples() {
        let r = SignalSamples::FeedbackCounts {
            positive: 0,
            negative: 0,
        };
        let c = SignalSamples::FeedbackCounts {
            positive: 1,
            negative: 1,
        };
        assert!(matches!(
            compute_feedback("fb", &r, &c),
            Err(DriftMathError::TooFewSamples {
                side: "reference",
                ..
            })
        ));
    }

    // ---- null_rate ----

    #[test]
    fn null_rate_basic() {
        assert_eq!(null_rate(5, 5), 0.5);
        assert_eq!(null_rate(0, 10), 0.0);
        assert_eq!(null_rate(10, 0), 1.0);
        assert_eq!(null_rate(0, 0), 0.0);
    }

    // ---- document parse + validation ----

    fn doc_yaml() -> &'static str {
        r#"
schemaVersion: "1.0"
id: drift-1
name: Support drift signals
signals:
  - id: ticket_embedding_mmd
    kind: embeddingMmd
    dataset: tickets.prod
    threshold: 0.05
    window: 7d
  - id: eval_score_psi
    kind: evalScorePsi
    bins: 10
    dataset: support.eval.v7
    threshold: 0.25
  - id: ticket_null_rate
    kind: nullRate
    dataset: tickets.prod
    threshold: 0.02
    cooldown: 24h
"#
    }

    fn doc() -> DriftDoc {
        DriftDoc::from_yaml(doc_yaml()).unwrap()
    }

    #[test]
    fn doc_roundtrips() {
        let d = doc();
        assert_eq!(d.signals.len(), 3);
        assert!(matches!(d.signals[0].kind, DriftKind::EmbeddingMmd { .. }));
        assert!(matches!(
            d.signals[1].kind,
            DriftKind::EvalScorePsi { bins: 10 }
        ));
        assert!(matches!(d.signals[2].kind, DriftKind::NullRate));
        let d2 = DriftDoc::from_yaml(&d.to_yaml().unwrap()).unwrap();
        assert_eq!(d, d2);
    }

    #[test]
    fn validate_happy_path() {
        assert_eq!(validate(&doc()), Ok(()));
    }

    #[test]
    fn rejects_bad_schema_version() {
        let mut d = doc();
        d.schema_version = "0.9".into();
        assert!(matches!(
            validate(&d),
            Err(DriftValidationError::SchemaVersion { .. })
        ));
    }

    #[test]
    fn rejects_empty_signals() {
        let mut d = doc();
        d.signals.clear();
        assert_eq!(validate(&d), Err(DriftValidationError::NoSignals));
    }

    #[test]
    fn rejects_duplicate_signal_ids() {
        let mut d = doc();
        let dup = d.signals[0].clone();
        d.signals.push(dup);
        assert!(matches!(
            validate(&d),
            Err(DriftValidationError::DuplicateSignalId { .. })
        ));
    }

    #[test]
    fn rejects_negative_threshold() {
        let mut d = doc();
        d.signals[0].threshold = -0.01;
        assert!(matches!(
            validate(&d),
            Err(DriftValidationError::BadThreshold { .. })
        ));
    }

    #[test]
    fn rejects_psi_bins_below_two() {
        let mut d = doc();
        if let DriftKind::EvalScorePsi { bins } = &mut d.signals[1].kind {
            *bins = 1;
        }
        assert!(matches!(
            validate(&d),
            Err(DriftValidationError::BadBins { .. })
        ));
    }

    // ---- evaluate ----

    fn samples_clean() -> (DriftSamples, DriftSamples) {
        // No drift: ref == cur for each signal.
        let xs: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64, (i * 2) as f64]).collect();
        let scores: Vec<f64> = (0..100).map(|i| 0.7 + (i as f64) * 0.001).collect();

        let mut ref_map = BTreeMap::new();
        ref_map.insert(
            "ticket_embedding_mmd".into(),
            SignalSamples::EmbeddingVectors {
                vectors: xs.clone(),
            },
        );
        ref_map.insert(
            "eval_score_psi".into(),
            SignalSamples::Scalars {
                values: scores.clone(),
            },
        );
        ref_map.insert(
            "ticket_null_rate".into(),
            SignalSamples::NullCounts {
                non_null_count: 950,
                null_count: 50,
            },
        );
        let cur_map = ref_map.clone();
        (DriftSamples(ref_map), DriftSamples(cur_map))
    }

    #[test]
    fn evaluate_clean_report() {
        let (r, c) = samples_clean();
        let rep = evaluate(&doc(), &r, &c);
        assert!(!rep.tripped);
        assert!(!rep.insufficient);
        assert_eq!(rep.scores.len(), 3);
        for s in &rep.scores {
            assert_eq!(s.outcome, TripOutcome::Ok, "signal {s:?}");
        }
    }

    #[test]
    fn evaluate_mmd_trip() {
        let (r, mut c) = samples_clean();
        // Shift current MMD samples heavily.
        c.0.insert(
            "ticket_embedding_mmd".into(),
            SignalSamples::EmbeddingVectors {
                vectors: (0..20).map(|i| vec![i as f64 + 50.0, 0.0]).collect(),
            },
        );
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.tripped);
        let mmd = rep
            .scores
            .iter()
            .find(|s| s.signal_id == "ticket_embedding_mmd")
            .unwrap();
        assert_eq!(mmd.outcome, TripOutcome::Tripped);
    }

    #[test]
    fn evaluate_psi_trip() {
        let (r, mut c) = samples_clean();
        c.0.insert(
            "eval_score_psi".into(),
            SignalSamples::Scalars {
                values: vec![0.0; 100], // all below reference range
            },
        );
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.tripped);
        let psi_s = rep
            .scores
            .iter()
            .find(|s| s.signal_id == "eval_score_psi")
            .unwrap();
        assert_eq!(psi_s.outcome, TripOutcome::Tripped);
    }

    #[test]
    fn evaluate_null_rate_trip() {
        let (r, mut c) = samples_clean();
        c.0.insert(
            "ticket_null_rate".into(),
            SignalSamples::NullCounts {
                non_null_count: 500,
                null_count: 500, // rate jumps from 5% to 50%
            },
        );
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.tripped);
        let nr = rep
            .scores
            .iter()
            .find(|s| s.signal_id == "ticket_null_rate")
            .unwrap();
        assert_eq!(nr.outcome, TripOutcome::Tripped);
        // Value is the delta (0.5 - 0.05 = 0.45).
        assert!((nr.value.unwrap() - 0.45).abs() < 1e-9);
    }

    #[test]
    fn evaluate_missing_samples_is_insufficient() {
        let (r, mut c) = samples_clean();
        c.0.remove("ticket_embedding_mmd");
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.insufficient);
        assert!(!rep.tripped);
        let mmd = rep
            .scores
            .iter()
            .find(|s| s.signal_id == "ticket_embedding_mmd")
            .unwrap();
        assert_eq!(mmd.outcome, TripOutcome::Insufficient);
    }

    #[test]
    fn evaluate_kind_mismatch_is_insufficient() {
        let (r, mut c) = samples_clean();
        // Wire scalar samples into the MMD signal slot.
        c.0.insert(
            "ticket_embedding_mmd".into(),
            SignalSamples::Scalars {
                values: vec![0.1, 0.2, 0.3],
            },
        );
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.insufficient);
        let mmd = rep
            .scores
            .iter()
            .find(|s| s.signal_id == "ticket_embedding_mmd")
            .unwrap();
        assert_eq!(mmd.outcome, TripOutcome::Insufficient);
    }

    #[test]
    fn evaluate_trip_plus_insufficient_folds_tripped() {
        let (r, mut c) = samples_clean();
        // MMD trips.
        c.0.insert(
            "ticket_embedding_mmd".into(),
            SignalSamples::EmbeddingVectors {
                vectors: (0..20).map(|i| vec![i as f64 + 50.0, 0.0]).collect(),
            },
        );
        // PSI samples missing.
        c.0.remove("eval_score_psi");
        let rep = evaluate(&doc(), &r, &c);
        assert!(rep.tripped);
        // insufficient hidden when a hard trip dominates
        assert!(!rep.insufficient);
    }
}
