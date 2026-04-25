//! Streaming drift — sliding-window state on top of the math kernels.
//!
//! [`StreamingDriftEngine`] is what a continuously-running orchestrator
//! holds: per-signal sliding windows of recent observations, a
//! reference window pinned at deploy time, and per-signal cooldown
//! tracking so the same drift event doesn't keep firing. Calling
//! [`observe`](StreamingDriftEngine::observe) is O(1); calling
//! [`evaluate`](StreamingDriftEngine::evaluate) trims expired
//! observations, runs the math kernels in the parent module, and
//! folds in cooldown to produce a [`StreamingReport`].
//!
//! # Time model
//!
//! Timestamps are caller-supplied nanoseconds since the Unix epoch
//! (`i64`). The engine never calls `SystemTime::now` — same discipline
//! as the audit pack, same reason: byte-reproducibility. The caller's
//! monotonic clock is the source of truth.
//!
//! # Window specification
//!
//! [`WindowSpec`] supports two flavours:
//!
//! * `SampleCount { max_n }` — keep the most recent `max_n`
//!   observations. Eviction is order-only; no clock involvement.
//! * `Duration { max_ns }` — keep observations newer than
//!   `now_ns − max_ns`. Time-evicted at evaluate-time.
//!
//! Parse human-friendly strings via [`WindowSpec::parse`] —
//! `"7d"` / `"24h"` / `"30m"` / `"45s"` for durations, or `"1000n"`
//! for sample counts.
//!
//! # Cooldown
//!
//! Each signal carries an optional cooldown duration (also a
//! human-friendly string at the document layer; parsed via
//! [`parse_duration_ns`]). After a signal fires, subsequent
//! evaluations within the cooldown window report the score
//! truthfully but mark it as suppressed (`fired = false` in
//! [`StreamingScore`]). The orchestrator keys retrain decisions on
//! `fired`, not on the raw `outcome`.
//!
//! # What's deliberately *not* here
//!
//! * Persistence — `StreamingDriftEngine` is `Serialize` /
//!   `Deserialize` so the caller can snapshot it. Where to store the
//!   snapshot is an orchestrator concern.
//! * Multi-tenant isolation — one engine per project. Sharing across
//!   tenants is a registry-layer responsibility.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{
    compute_feedback, compute_mmd, compute_null_rate, compute_psi, kind_label, DriftDoc, DriftKind,
    DriftScore, DriftSignal, SignalSamples, TripOutcome,
};

// ---------------------------------------------------------------------------
// Window specification + parsing
// ---------------------------------------------------------------------------

/// How a window evicts old observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum WindowSpec {
    /// Retain the most recent `max_n` observations regardless of time.
    /// Cheap, predictable; the right shape when the underlying signal
    /// is sample-count-natural (one observation per request).
    SampleCount {
        /// Maximum window size.
        max_n: usize,
    },
    /// Retain observations newer than `now − max_ns`. Time-evicted at
    /// evaluate-time, so observe() stays O(1).
    Duration {
        /// Maximum window age in nanoseconds. Use [`parse_duration_ns`]
        /// to construct from a human string.
        max_ns: i64,
    },
}

impl WindowSpec {
    /// Parse a window-spec string. Forms:
    ///
    /// * `"7d"`, `"24h"`, `"30m"`, `"45s"` — duration window.
    /// * `"1000n"` — sample-count window of 1000 observations.
    ///
    /// Empty / malformed strings return [`WindowParseError`].
    pub fn parse(s: &str) -> Result<Self, WindowParseError> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(WindowParseError::Empty);
        }
        let (num_part, unit) =
            trimmed.split_at(trimmed.find(|c: char| !c.is_ascii_digit()).ok_or(
                WindowParseError::MissingUnit {
                    raw: trimmed.to_string(),
                },
            )?);
        let n: u64 = num_part.parse().map_err(|_| WindowParseError::BadNumber {
            raw: trimmed.to_string(),
        })?;
        match unit {
            "n" => Ok(WindowSpec::SampleCount { max_n: n as usize }),
            "s" | "m" | "h" | "d" => Ok(WindowSpec::Duration {
                max_ns: scale_duration_ns(n, unit)?,
            }),
            other => Err(WindowParseError::UnknownUnit {
                unit: other.to_string(),
            }),
        }
    }
}

/// Parse a duration-only string (no `"n"` form) into nanoseconds.
/// Used for the `cooldown` field of a [`DriftSignal`].
pub fn parse_duration_ns(s: &str) -> Result<i64, WindowParseError> {
    match WindowSpec::parse(s)? {
        WindowSpec::Duration { max_ns } => Ok(max_ns),
        WindowSpec::SampleCount { .. } => {
            Err(WindowParseError::ExpectedDuration { raw: s.to_string() })
        }
    }
}

fn scale_duration_ns(n: u64, unit: &str) -> Result<i64, WindowParseError> {
    let mul: i128 = match unit {
        "s" => 1_000_000_000,
        "m" => 60 * 1_000_000_000,
        "h" => 3_600 * 1_000_000_000,
        "d" => 86_400 * 1_000_000_000,
        other => {
            return Err(WindowParseError::UnknownUnit {
                unit: other.to_string(),
            })
        }
    };
    let total: i128 = (n as i128) * mul;
    i64::try_from(total).map_err(|_| WindowParseError::Overflow {
        raw: format!("{n}{unit}"),
    })
}

/// Errors from window-spec / duration parsing.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum WindowParseError {
    /// Empty string.
    #[error("window spec is empty")]
    Empty,

    /// No unit suffix found (e.g. just digits with no `s`/`m`/`h`/`d`/`n`).
    #[error("window spec {raw:?} has no unit suffix")]
    MissingUnit {
        /// The raw input.
        raw: String,
    },

    /// Numeric prefix didn't parse.
    #[error("window spec {raw:?} numeric prefix didn't parse")]
    BadNumber {
        /// The raw input.
        raw: String,
    },

    /// Unit suffix isn't one of the recognised forms.
    #[error("window spec unit {unit:?} not supported (expected s/m/h/d for durations, n for sample counts)")]
    UnknownUnit {
        /// Suffix found.
        unit: String,
    },

    /// Sample-count form supplied where a duration was required.
    #[error("expected a duration ({raw:?} is a sample-count form)")]
    ExpectedDuration {
        /// The raw input.
        raw: String,
    },

    /// Duration overflows `i64` nanoseconds. Practically: > ~290 years.
    #[error("duration {raw:?} overflows i64 nanoseconds")]
    Overflow {
        /// The raw input.
        raw: String,
    },
}

// ---------------------------------------------------------------------------
// Per-signal sliding window
// ---------------------------------------------------------------------------

/// One time-stamped observation. The shape mirrors a single-row
/// projection of [`SignalSamples`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Observation {
    /// One embedding vector (for `EmbeddingMmd`).
    Embedding {
        /// d-dim vector.
        vector: Vec<f64>,
    },
    /// One scalar (for `EvalScorePsi`).
    Scalar {
        /// The value.
        value: f64,
    },
    /// One null/non-null bucket increment (for `NullRate`).
    NullBucket {
        /// Number of present observations in this batch.
        non_null: u64,
        /// Number of null/missing observations in this batch.
        null: u64,
    },
    /// One feedback bucket increment (for `FeedbackScore`).
    FeedbackBucket {
        /// Positive-feedback count in this batch.
        positive: u64,
        /// Negative-feedback count in this batch.
        negative: u64,
    },
}

/// Per-signal sliding window. Holds a fixed reference + a deque of
/// recent observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalWindow {
    /// Window-eviction policy.
    pub spec: WindowSpec,
    /// Reference samples, fixed for the window's lifetime. Only
    /// replaceable via [`StreamingDriftEngine::set_reference`].
    pub reference: SignalSamples,
    /// Time-stamped observation history. Newest at the back.
    pub observations: VecDeque<TimedObservation>,
}

/// Observation paired with its timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimedObservation {
    /// Caller-supplied timestamp at observation time. Source-of-truth
    /// for time-based eviction; ignored by sample-count windows.
    pub at_epoch_ns: i64,
    /// The observation itself.
    pub observation: Observation,
}

impl SignalWindow {
    fn trim(&mut self, now_ns: i64) {
        match self.spec {
            WindowSpec::SampleCount { max_n } => {
                while self.observations.len() > max_n {
                    self.observations.pop_front();
                }
            }
            WindowSpec::Duration { max_ns } => {
                let cutoff = now_ns.saturating_sub(max_ns);
                while let Some(front) = self.observations.front() {
                    if front.at_epoch_ns < cutoff {
                        self.observations.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn current_samples(&self) -> SignalSamples {
        match &self.reference {
            SignalSamples::EmbeddingVectors { .. } => {
                let vectors = self
                    .observations
                    .iter()
                    .filter_map(|o| match &o.observation {
                        Observation::Embedding { vector } => Some(vector.clone()),
                        _ => None,
                    })
                    .collect();
                SignalSamples::EmbeddingVectors { vectors }
            }
            SignalSamples::Scalars { .. } => {
                let values = self
                    .observations
                    .iter()
                    .filter_map(|o| match o.observation {
                        Observation::Scalar { value } => Some(value),
                        _ => None,
                    })
                    .collect();
                SignalSamples::Scalars { values }
            }
            SignalSamples::NullCounts { .. } => {
                let (non_null, null) = self
                    .observations
                    .iter()
                    .filter_map(|o| match o.observation {
                        Observation::NullBucket { non_null, null } => Some((non_null, null)),
                        _ => None,
                    })
                    .fold((0u64, 0u64), |acc, (n, u)| (acc.0 + n, acc.1 + u));
                SignalSamples::NullCounts {
                    non_null_count: non_null,
                    null_count: null,
                }
            }
            SignalSamples::FeedbackCounts { .. } => {
                let (positive, negative) = self
                    .observations
                    .iter()
                    .filter_map(|o| match o.observation {
                        Observation::FeedbackBucket { positive, negative } => {
                            Some((positive, negative))
                        }
                        _ => None,
                    })
                    .fold((0u64, 0u64), |acc, (p, n)| (acc.0 + p, acc.1 + n));
                SignalSamples::FeedbackCounts { positive, negative }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Engine + report
// ---------------------------------------------------------------------------

/// Streaming drift engine — one per project / per drift document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingDriftEngine {
    /// Document this engine evaluates against. Cloned in at
    /// construction; mutate via the registry layer if it ever changes.
    pub doc: DriftDoc,
    /// Per-signal sliding windows.
    pub windows: BTreeMap<String, SignalWindow>,
    /// Per-signal cooldown durations (parsed once at construction).
    /// `None` means no cooldown — every trip fires.
    pub cooldown_ns: BTreeMap<String, Option<i64>>,
    /// Last-fire timestamp per signal. Reset by [`reset_cooldowns`](Self::reset_cooldowns).
    pub last_fired_at_ns: BTreeMap<String, i64>,
}

/// Errors from engine construction / mutation.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum StreamingError {
    /// Reference samples are missing for a signal in the doc.
    #[error("signal {signal:?}: missing reference samples")]
    MissingReference {
        /// Signal id.
        signal: String,
    },

    /// Window spec is missing for a signal.
    #[error("signal {signal:?}: missing window spec")]
    MissingWindowSpec {
        /// Signal id.
        signal: String,
    },

    /// `window` field on a signal failed to parse.
    #[error("signal {signal:?}: window parse failed: {source}")]
    WindowParse {
        /// Signal id.
        signal: String,
        /// Underlying parse error.
        #[source]
        source: WindowParseError,
    },

    /// `cooldown` field on a signal failed to parse.
    #[error("signal {signal:?}: cooldown parse failed: {source}")]
    CooldownParse {
        /// Signal id.
        signal: String,
        /// Underlying parse error.
        #[source]
        source: WindowParseError,
    },

    /// Signal id referenced via [`StreamingDriftEngine::observe`] /
    /// [`StreamingDriftEngine::set_reference`] isn't in the doc.
    #[error("signal {signal:?} is not declared in the drift document")]
    UnknownSignal {
        /// Signal id.
        signal: String,
    },

    /// Observation kind doesn't match the signal's `DriftKind`.
    #[error("signal {signal:?}: observation kind {got:?} doesn't match signal kind {expected:?}")]
    ObservationKindMismatch {
        /// Signal id.
        signal: String,
        /// Kind expected (driven by the signal's `DriftKind`).
        expected: &'static str,
        /// Kind supplied.
        got: &'static str,
    },

    /// Reference samples kind doesn't match the signal's `DriftKind`.
    #[error("signal {signal:?}: reference kind {got:?} doesn't match signal kind {expected:?}")]
    ReferenceKindMismatch {
        /// Signal id.
        signal: String,
        /// Kind expected.
        expected: &'static str,
        /// Kind supplied.
        got: &'static str,
    },
}

impl StreamingDriftEngine {
    /// Build an engine from a doc + per-signal references + per-signal
    /// window specs. Parses each signal's `cooldown` string (if any)
    /// up front so runtime never re-parses.
    pub fn new(
        doc: DriftDoc,
        references: BTreeMap<String, SignalSamples>,
        window_specs: BTreeMap<String, WindowSpec>,
    ) -> Result<Self, StreamingError> {
        let mut windows = BTreeMap::new();
        let mut cooldown_ns = BTreeMap::new();

        for sig in &doc.signals {
            let reference = references.get(&sig.id).cloned().ok_or_else(|| {
                StreamingError::MissingReference {
                    signal: sig.id.clone(),
                }
            })?;
            check_reference_kind(sig, &reference)?;

            let spec =
                *window_specs
                    .get(&sig.id)
                    .ok_or_else(|| StreamingError::MissingWindowSpec {
                        signal: sig.id.clone(),
                    })?;

            windows.insert(
                sig.id.clone(),
                SignalWindow {
                    spec,
                    reference,
                    observations: VecDeque::new(),
                },
            );

            let cd = match &sig.cooldown {
                Some(s) => {
                    Some(
                        parse_duration_ns(s).map_err(|e| StreamingError::CooldownParse {
                            signal: sig.id.clone(),
                            source: e,
                        })?,
                    )
                }
                None => None,
            };
            cooldown_ns.insert(sig.id.clone(), cd);
        }

        Ok(Self {
            doc,
            windows,
            cooldown_ns,
            last_fired_at_ns: BTreeMap::new(),
        })
    }

    /// Append an observation to a signal's window. O(1).
    ///
    /// `at_epoch_ns` is caller-supplied wall-clock time. Sample-count
    /// windows enforce capacity here so memory stays bounded; time
    /// windows only evict on [`evaluate`](Self::evaluate) since they
    /// need `now`.
    pub fn observe(
        &mut self,
        signal_id: &str,
        observation: Observation,
        at_epoch_ns: i64,
    ) -> Result<(), StreamingError> {
        let signal = self
            .doc
            .signals
            .iter()
            .find(|s| s.id == signal_id)
            .ok_or_else(|| StreamingError::UnknownSignal {
                signal: signal_id.to_string(),
            })?;
        check_observation_kind(signal, &observation)?;

        let window = self
            .windows
            .get_mut(signal_id)
            .expect("window present whenever doc has the signal — checked at new()");
        window.observations.push_back(TimedObservation {
            at_epoch_ns,
            observation,
        });
        // Eager trim for sample-count windows so memory is bounded
        // without needing an evaluate() call.
        if matches!(window.spec, WindowSpec::SampleCount { .. }) {
            window.trim(at_epoch_ns);
        }
        Ok(())
    }

    /// Replace a signal's reference samples. Use after a successful
    /// promotion — the new champion's window becomes the reference
    /// for the next eval cycle.
    pub fn set_reference(
        &mut self,
        signal_id: &str,
        reference: SignalSamples,
    ) -> Result<(), StreamingError> {
        let signal = self
            .doc
            .signals
            .iter()
            .find(|s| s.id == signal_id)
            .ok_or_else(|| StreamingError::UnknownSignal {
                signal: signal_id.to_string(),
            })?;
        check_reference_kind(signal, &reference)?;
        self.windows
            .get_mut(signal_id)
            .expect("window present whenever doc has the signal — checked at new()")
            .reference = reference;
        Ok(())
    }

    /// Forget all per-signal cooldown state. Useful when the
    /// orchestrator restarts and doesn't want to inherit the previous
    /// process's "do not fire" window.
    pub fn reset_cooldowns(&mut self) {
        self.last_fired_at_ns.clear();
    }

    /// Evaluate every signal against its current sliding window. Time
    /// eviction runs first; cooldown is checked after the math kernel.
    /// `now_ns` is caller-supplied — engine never reads the system clock.
    pub fn evaluate(&mut self, now_ns: i64) -> StreamingReport {
        let mut scores = Vec::with_capacity(self.doc.signals.len());
        let mut any_fired = false;

        // Trim windows up front so all math runs against the same time horizon.
        for window in self.windows.values_mut() {
            window.trim(now_ns);
        }

        for signal in &self.doc.signals {
            let window = self
                .windows
                .get(&signal.id)
                .expect("window present whenever doc has the signal");
            let current = window.current_samples();
            let score = score_signal(signal, &window.reference, &current);
            let cooldown_remaining = match self.last_fired_at_ns.get(&signal.id) {
                Some(last) => match self.cooldown_ns.get(&signal.id).copied().flatten() {
                    Some(cd) => {
                        let until = last.saturating_add(cd);
                        let remaining = until.saturating_sub(now_ns);
                        if remaining > 0 {
                            Some(remaining)
                        } else {
                            None
                        }
                    }
                    None => None,
                },
                None => None,
            };
            let fired =
                matches!(score.outcome, TripOutcome::Tripped) && cooldown_remaining.is_none();
            if fired {
                self.last_fired_at_ns.insert(signal.id.clone(), now_ns);
                any_fired = true;
            }
            scores.push(StreamingScore {
                score,
                fired,
                cooldown_remaining_ns: cooldown_remaining,
            });
        }

        StreamingReport { scores, any_fired }
    }
}

/// Result of a streaming evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamingReport {
    /// Per-signal scores in `DriftDoc::signals` order.
    pub scores: Vec<StreamingScore>,
    /// Any signal `fired` (tripped AND not in cooldown) — the
    /// "should the orchestrator act?" boolean.
    pub any_fired: bool,
}

/// Per-signal entry in a [`StreamingReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamingScore {
    /// Underlying drift score (value, threshold, outcome, detail).
    pub score: DriftScore,
    /// `true` if the signal tripped AND is not in cooldown.
    pub fired: bool,
    /// Nanoseconds until cooldown expires; `None` if not in cooldown.
    /// Surfaced for observability — auditors see "would have fired
    /// but cooldown'd for another 12h".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_remaining_ns: Option<i64>,
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

fn check_reference_kind(
    signal: &DriftSignal,
    samples: &SignalSamples,
) -> Result<(), StreamingError> {
    let expected = expected_kind(&signal.kind);
    let got = samples_kind(samples);
    if expected != got {
        Err(StreamingError::ReferenceKindMismatch {
            signal: signal.id.clone(),
            expected,
            got,
        })
    } else {
        Ok(())
    }
}

fn check_observation_kind(signal: &DriftSignal, obs: &Observation) -> Result<(), StreamingError> {
    let expected = expected_kind(&signal.kind);
    let got = observation_kind(obs);
    if expected != got {
        Err(StreamingError::ObservationKindMismatch {
            signal: signal.id.clone(),
            expected,
            got,
        })
    } else {
        Ok(())
    }
}

fn expected_kind(k: &DriftKind) -> &'static str {
    match k {
        DriftKind::EmbeddingMmd { .. } => "embeddingVectors",
        DriftKind::EvalScorePsi { .. } => "scalars",
        DriftKind::NullRate => "nullCounts",
        DriftKind::FeedbackScore => "feedbackCounts",
    }
}

fn samples_kind(s: &SignalSamples) -> &'static str {
    match s {
        SignalSamples::EmbeddingVectors { .. } => "embeddingVectors",
        SignalSamples::Scalars { .. } => "scalars",
        SignalSamples::NullCounts { .. } => "nullCounts",
        SignalSamples::FeedbackCounts { .. } => "feedbackCounts",
    }
}

fn observation_kind(o: &Observation) -> &'static str {
    match o {
        Observation::Embedding { .. } => "embeddingVectors",
        Observation::Scalar { .. } => "scalars",
        Observation::NullBucket { .. } => "nullCounts",
        Observation::FeedbackBucket { .. } => "feedbackCounts",
    }
}

fn score_signal(
    signal: &DriftSignal,
    reference: &SignalSamples,
    current: &SignalSamples,
) -> DriftScore {
    let kind_label_str = kind_label(&signal.kind);
    let computed = match &signal.kind {
        DriftKind::EmbeddingMmd { bandwidth } => {
            compute_mmd(&signal.id, reference, current, *bandwidth)
        }
        DriftKind::EvalScorePsi { bins } => compute_psi(&signal.id, reference, current, *bins),
        DriftKind::NullRate => compute_null_rate(&signal.id, reference, current),
        DriftKind::FeedbackScore => compute_feedback(&signal.id, reference, current),
    };
    match computed {
        Err(err) => DriftScore {
            signal_id: signal.id.clone(),
            kind_label: kind_label_str,
            value: None,
            threshold: signal.threshold,
            outcome: TripOutcome::Insufficient,
            detail: format!("{}: {err}", signal.id),
        },
        Ok(value) => {
            let tripped = value > signal.threshold;
            DriftScore {
                signal_id: signal.id.clone(),
                kind_label: kind_label_str.clone(),
                value: Some(value),
                threshold: signal.threshold,
                outcome: if tripped {
                    TripOutcome::Tripped
                } else {
                    TripOutcome::Ok
                },
                detail: format!(
                    "{} ({}): value {value:.4} {} threshold {:.4}",
                    signal.id,
                    kind_label_str,
                    if tripped { ">" } else { "≤" },
                    signal.threshold
                ),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SCHEMA_VERSION;

    const NS_PER_SEC: i64 = 1_000_000_000;
    const NS_PER_HOUR: i64 = 3_600 * NS_PER_SEC;

    // ---- WindowSpec parsing ----

    #[test]
    fn parses_duration_forms() {
        assert_eq!(
            WindowSpec::parse("45s").unwrap(),
            WindowSpec::Duration {
                max_ns: 45 * NS_PER_SEC
            }
        );
        assert_eq!(
            WindowSpec::parse("30m").unwrap(),
            WindowSpec::Duration {
                max_ns: 30 * 60 * NS_PER_SEC
            }
        );
        assert_eq!(
            WindowSpec::parse("24h").unwrap(),
            WindowSpec::Duration {
                max_ns: 24 * NS_PER_HOUR
            }
        );
        assert_eq!(
            WindowSpec::parse("7d").unwrap(),
            WindowSpec::Duration {
                max_ns: 7 * 24 * NS_PER_HOUR
            }
        );
    }

    #[test]
    fn parses_sample_count_form() {
        assert_eq!(
            WindowSpec::parse("1000n").unwrap(),
            WindowSpec::SampleCount { max_n: 1000 }
        );
    }

    #[test]
    fn rejects_empty_or_unitless_or_unknown_unit() {
        assert!(matches!(
            WindowSpec::parse(""),
            Err(WindowParseError::Empty)
        ));
        assert!(matches!(
            WindowSpec::parse("1000"),
            Err(WindowParseError::MissingUnit { .. })
        ));
        assert!(matches!(
            WindowSpec::parse("100z"),
            Err(WindowParseError::UnknownUnit { .. })
        ));
        // Non-digit prefix: split lands at index 0 → empty numeric
        // prefix → BadNumber (not MissingUnit). Either way it's a
        // typed failure, so callers can branch.
        assert!(matches!(
            WindowSpec::parse("abc7d"),
            Err(WindowParseError::BadNumber { .. })
        ));
    }

    #[test]
    fn parse_duration_rejects_sample_count() {
        assert!(matches!(
            parse_duration_ns("100n"),
            Err(WindowParseError::ExpectedDuration { .. })
        ));
    }

    // ---- engine fixture ----

    fn doc_with_null_rate(threshold: f64, cooldown: Option<&str>) -> DriftDoc {
        DriftDoc {
            schema_version: SCHEMA_VERSION.into(),
            id: "stream-test".into(),
            name: "test".into(),
            description: None,
            signals: vec![DriftSignal {
                id: "nulls".into(),
                kind: DriftKind::NullRate,
                dataset: "test".into(),
                threshold,
                window: Some("1h".into()),
                cooldown: cooldown.map(String::from),
            }],
        }
    }

    fn doc_with_feedback() -> DriftDoc {
        DriftDoc {
            schema_version: SCHEMA_VERSION.into(),
            id: "stream-test-fb".into(),
            name: "test".into(),
            description: None,
            signals: vec![DriftSignal {
                id: "fb".into(),
                kind: DriftKind::FeedbackScore,
                dataset: "test".into(),
                threshold: 0.05,
                window: None,
                cooldown: None,
            }],
        }
    }

    fn engine_null(
        threshold: f64,
        cooldown: Option<&str>,
        spec: WindowSpec,
        ref_non_null: u64,
        ref_null: u64,
    ) -> StreamingDriftEngine {
        let mut refs = BTreeMap::new();
        refs.insert(
            "nulls".into(),
            SignalSamples::NullCounts {
                non_null_count: ref_non_null,
                null_count: ref_null,
            },
        );
        let mut specs = BTreeMap::new();
        specs.insert("nulls".into(), spec);
        StreamingDriftEngine::new(doc_with_null_rate(threshold, cooldown), refs, specs).unwrap()
    }

    // ---- engine behaviour ----

    #[test]
    fn empty_window_for_null_rate_evaluates_against_zero_observed() {
        // Null-rate is the special case that DOESN'T need samples to
        // produce a finite value: an empty window means "no nulls and
        // no non-nulls observed" → cur_rate = 0.0 → diff against the
        // 5% reference is -0.05, which is < threshold → Ok.
        // (For MMD/PSI an empty window would be Insufficient; tested
        // separately via [`empty_window_for_mmd_is_insufficient`].)
        let mut e = engine_null(0.02, None, WindowSpec::SampleCount { max_n: 10 }, 950, 50);
        let r = e.evaluate(0);
        assert_eq!(r.scores.len(), 1);
        assert_eq!(r.scores[0].score.outcome, TripOutcome::Ok);
        assert!(!r.any_fired);
    }

    #[test]
    fn empty_window_for_mmd_is_insufficient() {
        let doc = DriftDoc {
            schema_version: SCHEMA_VERSION.into(),
            id: "stream-test-mmd".into(),
            name: "test".into(),
            description: None,
            signals: vec![DriftSignal {
                id: "emb".into(),
                kind: DriftKind::EmbeddingMmd { bandwidth: None },
                dataset: "test".into(),
                threshold: 0.05,
                window: None,
                cooldown: None,
            }],
        };
        let mut refs = BTreeMap::new();
        refs.insert(
            "emb".into(),
            SignalSamples::EmbeddingVectors {
                vectors: vec![vec![0.0, 0.0], vec![0.1, 0.1]],
            },
        );
        let mut specs = BTreeMap::new();
        specs.insert("emb".into(), WindowSpec::SampleCount { max_n: 10 });
        let mut e = StreamingDriftEngine::new(doc, refs, specs).unwrap();
        let r = e.evaluate(0);
        assert_eq!(r.scores[0].score.outcome, TripOutcome::Insufficient);
    }

    #[test]
    fn sample_count_window_evicts_oldest_on_observe() {
        let mut e = engine_null(0.02, None, WindowSpec::SampleCount { max_n: 3 }, 950, 50);
        for ns in 1..=10 {
            e.observe(
                "nulls",
                Observation::NullBucket {
                    non_null: 1,
                    null: 0,
                },
                ns,
            )
            .unwrap();
        }
        let win = &e.windows["nulls"];
        assert_eq!(win.observations.len(), 3);
        // Newest at the back; oldest of the surviving three is at_ns=8.
        assert_eq!(win.observations.front().unwrap().at_epoch_ns, 8);
    }

    #[test]
    fn time_window_evicts_on_evaluate() {
        let mut e = engine_null(
            0.02,
            None,
            WindowSpec::Duration {
                max_ns: NS_PER_HOUR,
            },
            950,
            50,
        );
        // Two old + two new observations.
        e.observe(
            "nulls",
            Observation::NullBucket {
                non_null: 1,
                null: 0,
            },
            0,
        )
        .unwrap();
        e.observe(
            "nulls",
            Observation::NullBucket {
                non_null: 1,
                null: 0,
            },
            NS_PER_SEC,
        )
        .unwrap();
        // jump 2h forward
        let now = 2 * NS_PER_HOUR;
        e.observe(
            "nulls",
            Observation::NullBucket {
                non_null: 1,
                null: 0,
            },
            now,
        )
        .unwrap();
        e.observe(
            "nulls",
            Observation::NullBucket {
                non_null: 1,
                null: 0,
            },
            now + NS_PER_SEC,
        )
        .unwrap();
        // Pre-evaluate: all four still in deque (time eviction is lazy).
        assert_eq!(e.windows["nulls"].observations.len(), 4);
        e.evaluate(now);
        // Two old observations evicted, two new survive.
        assert_eq!(e.windows["nulls"].observations.len(), 2);
    }

    #[test]
    fn null_rate_jump_trips_then_cooldown_suppresses() {
        // Reference rate 5%. Window observations show 50% nulls.
        let mut e = engine_null(
            0.02,
            Some("1h"),
            WindowSpec::SampleCount { max_n: 100 },
            950,
            50,
        );
        // 50 paired nulls + 50 paired non-nulls in the current window.
        for i in 0..50 {
            e.observe(
                "nulls",
                Observation::NullBucket {
                    non_null: 0,
                    null: 1,
                },
                i,
            )
            .unwrap();
            e.observe(
                "nulls",
                Observation::NullBucket {
                    non_null: 1,
                    null: 0,
                },
                i + 100,
            )
            .unwrap();
        }
        let r1 = e.evaluate(1_000_000_000);
        assert!(r1.any_fired);
        assert_eq!(r1.scores[0].score.outcome, TripOutcome::Tripped);
        assert!(r1.scores[0].fired);

        // Re-evaluate within cooldown — still tripped, but suppressed.
        let r2 = e.evaluate(1_000_000_000 + 60 * NS_PER_SEC);
        assert!(!r2.any_fired);
        assert_eq!(r2.scores[0].score.outcome, TripOutcome::Tripped);
        assert!(!r2.scores[0].fired);
        assert!(r2.scores[0].cooldown_remaining_ns.unwrap() > 0);

        // After cooldown elapses, fires again.
        let r3 = e.evaluate(1_000_000_000 + 2 * NS_PER_HOUR);
        assert!(r3.any_fired);
        assert!(r3.scores[0].fired);
    }

    #[test]
    fn observation_kind_mismatch_is_typed_error() {
        let mut e = engine_null(0.02, None, WindowSpec::SampleCount { max_n: 10 }, 950, 50);
        let err = e
            .observe("nulls", Observation::Scalar { value: 0.0 }, 0)
            .unwrap_err();
        assert!(matches!(
            err,
            StreamingError::ObservationKindMismatch {
                expected: "nullCounts",
                got: "scalars",
                ..
            }
        ));
    }

    #[test]
    fn unknown_signal_observe_is_typed_error() {
        let mut e = engine_null(0.02, None, WindowSpec::SampleCount { max_n: 10 }, 950, 50);
        let err = e
            .observe(
                "ghost",
                Observation::NullBucket {
                    non_null: 1,
                    null: 0,
                },
                0,
            )
            .unwrap_err();
        assert!(matches!(err, StreamingError::UnknownSignal { .. }));
    }

    #[test]
    fn missing_reference_at_construction_is_typed_error() {
        let mut specs = BTreeMap::new();
        specs.insert("nulls".into(), WindowSpec::SampleCount { max_n: 10 });
        let err = StreamingDriftEngine::new(
            doc_with_null_rate(0.02, None),
            BTreeMap::new(), // no refs
            specs,
        )
        .unwrap_err();
        assert!(matches!(err, StreamingError::MissingReference { .. }));
    }

    #[test]
    fn missing_window_spec_at_construction_is_typed_error() {
        let mut refs = BTreeMap::new();
        refs.insert(
            "nulls".into(),
            SignalSamples::NullCounts {
                non_null_count: 1,
                null_count: 0,
            },
        );
        let err = StreamingDriftEngine::new(doc_with_null_rate(0.02, None), refs, BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, StreamingError::MissingWindowSpec { .. }));
    }

    #[test]
    fn bad_cooldown_string_at_construction_is_typed_error() {
        let mut refs = BTreeMap::new();
        refs.insert(
            "nulls".into(),
            SignalSamples::NullCounts {
                non_null_count: 1,
                null_count: 0,
            },
        );
        let mut specs = BTreeMap::new();
        specs.insert("nulls".into(), WindowSpec::SampleCount { max_n: 10 });
        let err = StreamingDriftEngine::new(
            doc_with_null_rate(0.02, Some("not-a-duration")),
            refs,
            specs,
        )
        .unwrap_err();
        assert!(matches!(err, StreamingError::CooldownParse { .. }));
    }

    // ---- feedbackScore ----

    #[test]
    fn feedback_drop_trips() {
        // Reference: 90% positive. Current window will be 70% — a 0.20
        // drop, well above the 0.05 threshold.
        let mut refs = BTreeMap::new();
        refs.insert(
            "fb".into(),
            SignalSamples::FeedbackCounts {
                positive: 90,
                negative: 10,
            },
        );
        let mut specs = BTreeMap::new();
        specs.insert("fb".into(), WindowSpec::SampleCount { max_n: 100 });
        let mut e = StreamingDriftEngine::new(doc_with_feedback(), refs, specs).unwrap();
        // 70 positive + 30 negative observations.
        for _ in 0..70 {
            e.observe(
                "fb",
                Observation::FeedbackBucket {
                    positive: 1,
                    negative: 0,
                },
                0,
            )
            .unwrap();
        }
        for _ in 0..30 {
            e.observe(
                "fb",
                Observation::FeedbackBucket {
                    positive: 0,
                    negative: 1,
                },
                0,
            )
            .unwrap();
        }
        let r = e.evaluate(0);
        assert!(r.any_fired, "feedback drop should trip; got {:?}", r);
        let s = &r.scores[0].score;
        // value = ref_mean - cur_mean = 0.90 - 0.70 = 0.20, > threshold 0.05.
        assert!((s.value.unwrap() - 0.20).abs() < 1e-9);
    }

    #[test]
    fn feedback_steady_does_not_trip() {
        // Reference: 80% positive. Current matches.
        let mut refs = BTreeMap::new();
        refs.insert(
            "fb".into(),
            SignalSamples::FeedbackCounts {
                positive: 80,
                negative: 20,
            },
        );
        let mut specs = BTreeMap::new();
        specs.insert("fb".into(), WindowSpec::SampleCount { max_n: 100 });
        let mut e = StreamingDriftEngine::new(doc_with_feedback(), refs, specs).unwrap();
        for _ in 0..80 {
            e.observe(
                "fb",
                Observation::FeedbackBucket {
                    positive: 1,
                    negative: 0,
                },
                0,
            )
            .unwrap();
        }
        for _ in 0..20 {
            e.observe(
                "fb",
                Observation::FeedbackBucket {
                    positive: 0,
                    negative: 1,
                },
                0,
            )
            .unwrap();
        }
        let r = e.evaluate(0);
        assert!(!r.any_fired);
        assert_eq!(r.scores[0].score.outcome, TripOutcome::Ok);
    }

    // ---- snapshot / round-trip ----

    #[test]
    fn engine_serde_round_trips() {
        // The engine is `Serialize + Deserialize` so the orchestrator
        // can snapshot it for crash recovery. Verify a non-empty
        // engine round-trips through JSON byte-for-byte.
        let mut e = engine_null(
            0.02,
            Some("1h"),
            WindowSpec::SampleCount { max_n: 100 },
            950,
            50,
        );
        for i in 0..5 {
            e.observe(
                "nulls",
                Observation::NullBucket {
                    non_null: 1,
                    null: 0,
                },
                i,
            )
            .unwrap();
        }
        let json = serde_json::to_string(&e).unwrap();
        let recovered: StreamingDriftEngine = serde_json::from_str(&json).unwrap();
        let json2 = serde_json::to_string(&recovered).unwrap();
        assert_eq!(json, json2);
    }
}
