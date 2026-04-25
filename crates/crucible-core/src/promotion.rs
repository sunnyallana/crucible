//! Promotion rule documents — the `.model.yaml` shape — and the
//! evaluator that turns two score matrices into a promote / reject /
//! needs-review decision.
//!
//! # Why this module exists
//!
//! "Auto-promote without a human in the hot path" is one of the three
//! USP claims (see `PLAN.md` §2 + §9). The promise is only credible if
//! the decision is reproducible, audit-friendly, and conservative on
//! safety: a challenger that regresses on a guardrail metric must be
//! rejected even when it beats the champion on every other metric.
//!
//! # Statistical approach
//!
//! Decisions split asymmetrically across the two check kinds:
//!
//! * **Must-beat** uses a paired bootstrap confidence interval on the
//!   per-golden score differences (challenger − champion). The rule
//!   passes only when the lower bound of the configured two-sided CI
//!   is at or above `delta`. This is the evidence bar for making a
//!   promotion *claim* — noise alone shouldn't let a challenger win.
//!
//! * **Must-not-regress** uses a point comparison on the mean
//!   difference. Guardrails are a floor; widening the floor with a
//!   CI on a large sample lets borderline regressions through, which
//!   is the exact failure mode that loses a compliance case. We take
//!   the more conservative choice here and trust `tolerance` to
//!   encode the operator's risk appetite directly.
//!
//! Both checks use paired differences (matched by golden id), so
//! goldens in only one matrix are silently ignored — the caller
//! controls symmetry by ensuring both score sets come from the same
//! eval-set version.
//!
//! # Reproducibility
//!
//! The bootstrap uses a deterministic SplitMix64 seeded from a
//! constant. Two runs over the same inputs produce byte-identical
//! reasons; that's load-bearing for audit-pack byte-reproducibility
//! (regulators hand two packs to an independent auditor and ask if
//! they came from the same run).

use std::collections::{BTreeMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SCHEMA_VERSION;

/// Bootstrap resample count. 10 000 is the standard trade-off between
/// CI-width noise and compute — doubling it halves the Monte-Carlo
/// error but costs linearly.
const BOOTSTRAP_SAMPLES: usize = 10_000;

/// SplitMix64 seed for the bootstrap. Fixed across releases so the
/// audit trail stays byte-reproducible. Changing this constant is a
/// schema-version bump.
const BOOTSTRAP_SEED: u64 = 0x0C8D_0CA7_C0FF_EE42;

// ---------------------------------------------------------------------------
// Document types
// ---------------------------------------------------------------------------

/// A promotion rule — the `.model.yaml` shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[schemars(
    title = "PromotionRule",
    description = "A Crucible promotion rule document (.model.yaml)"
)]
pub struct PromotionRule {
    /// Document schema version. Must equal [`crate::SCHEMA_VERSION`].
    pub schema_version: String,

    /// Metrics the challenger must beat the champion on. ALL entries
    /// must pass for the rule to promote.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub must_beat_on: Vec<MustBeat>,

    /// Metrics the challenger must not regress on. Guardrails — ALL
    /// entries must pass. A single failure here rejects regardless of
    /// must-beat outcomes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub must_not_regress_on: Vec<MustNotRegress>,

    /// Minimum paired-golden count required before the decision is
    /// considered trustworthy. Below this we return NeedsReview.
    pub min_eval_size: usize,

    /// Action directive for the orchestrator on a Promote decision.
    /// Not read by [`decide`]; carried through for downstream routing.
    pub on_win: Action,

    /// Action directive for the orchestrator on a Reject decision.
    /// Not read by [`decide`]; carried through for downstream routing.
    pub on_lose: Action,
}

/// One must-beat check: challenger beats champion by at least `delta`,
/// with CI lower bound at `confidence`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct MustBeat {
    /// Metric id — must exist in the eval set paired with this rule.
    pub metric: String,
    /// Required improvement, in the metric's own units.
    pub delta: f64,
    /// Two-sided CI level for the paired bootstrap, e.g. `0.95`.
    pub confidence: f64,
}

/// One must-not-regress check: mean drop must not exceed `tolerance`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct MustNotRegress {
    /// Metric id — must exist in the eval set paired with this rule.
    pub metric: String,
    /// Maximum allowed regression, in the metric's own units.
    pub tolerance: f64,
}

/// Orchestrator-facing side-effect directive. The evaluator doesn't
/// act on these; it returns a decision and lets the caller route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "camelCase")]
pub enum Action {
    /// Swap the challenger in as the new champion (blue/green alias).
    Promote,
    /// Drop the challenger without further action.
    Reject,
    /// Park the decision for a human approver to resolve.
    QueueForReview,
    /// Emit a notification on the named channel.
    Notify {
        /// Channel id (Slack channel, email alias, etc.).
        channel: String,
    },
}

// ---------------------------------------------------------------------------
// Score inputs
// ---------------------------------------------------------------------------

/// Per-golden scores for a single metric. Keys are golden ids as they
/// appear in the eval set; values are scores in the metric's own
/// units (ExactMatch is 0/1, LlmJudge on a 1-5 scale is 1..=5, etc.).
///
/// `#[serde(transparent)]` lets JSON fixtures be written as flat maps
/// without an explicit wrapper field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct MetricScores(pub BTreeMap<String, f64>);

/// Full score matrix handed to [`decide`] — metric id → per-golden
/// scores. Like [`MetricScores`], transparent so a JSON file can be
/// `{ "metricId": { "goldenId": 0.87, ... }, ... }`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct ScoreMatrix(pub BTreeMap<String, MetricScores>);

// ---------------------------------------------------------------------------
// Decision types
// ---------------------------------------------------------------------------

/// The outcome of evaluating a rule against two score matrices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "decision", rename_all = "camelCase")]
pub enum PromotionDecision {
    /// All checks passed with sufficient evidence. Orchestrator
    /// follows `rule.on_win`.
    Promote {
        /// Line-items for every check run. Passes included.
        reasons: Vec<Reason>,
    },
    /// At least one check failed with sufficient evidence. Orchestrator
    /// follows `rule.on_lose`. Safety-critical: takes precedence over
    /// insufficient-data states below.
    Reject {
        /// Line-items for every check run. Passes included.
        reasons: Vec<Reason>,
    },
    /// One or more checks couldn't be decided (too few paired
    /// goldens, below `min_eval_size`). Orchestrator queues for a
    /// human approver regardless of `on_win` / `on_lose`.
    NeedsReview {
        /// Line-items for every check run. Passes included.
        reasons: Vec<Reason>,
    },
}

/// One line-item in the decision trail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Reason {
    /// Metric id the check targeted, or `None` for rule-level checks
    /// (currently just `MinEvalSize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,

    /// Which check emitted this reason.
    pub check: CheckKind,

    /// Pass / fail / insufficient data.
    pub outcome: CheckOutcome,

    /// Pre-formatted sentence for the audit pack and CLI output.
    /// Contains the actual numeric values so a reader doesn't need
    /// to re-run the bootstrap to see what happened.
    pub detail: String,
}

/// Kinds of checks the evaluator runs. Values here mirror the rule
/// fields that triggered the check, so the audit pack can reconstruct
/// what the rule said without reading two documents.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum CheckKind {
    /// Must-beat check on a single metric.
    MustBeat {
        /// Required improvement.
        delta: f64,
        /// CI level.
        confidence: f64,
    },
    /// Must-not-regress check on a single metric.
    MustNotRegress {
        /// Regression tolerance.
        tolerance: f64,
    },
    /// Rule-level: paired eval size vs required floor.
    MinEvalSize {
        /// Required minimum.
        required: usize,
    },
}

/// Per-check outcome. Insufficient is a soft-fail — decide() promotes
/// it to NeedsReview unless a hard Failed is also present.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum CheckOutcome {
    /// Check passed.
    Passed,
    /// Check failed with evidence.
    Failed,
    /// Not enough data to decide this check.
    Insufficient,
}

// ---------------------------------------------------------------------------
// Parse helpers
// ---------------------------------------------------------------------------

impl PromotionRule {
    /// Parse a promotion rule from a YAML string.
    pub fn from_yaml(yaml: &str) -> Result<Self, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    /// Serialize a promotion rule to a YAML string.
    pub fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }
}

impl ScoreMatrix {
    /// Parse a score matrix from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Errors surfaced by [`validate`]. Formatted for direct CLI display.
#[derive(Debug, Error, PartialEq)]
pub enum PromotionValidationError {
    /// Document declared a schema version this build can't read.
    #[error("schemaVersion {found:?} is not supported (this build reads {expected:?})")]
    SchemaVersion {
        /// Version from the document.
        found: String,
        /// Version this build supports.
        expected: &'static str,
    },

    /// Rule has no must-beat checks. PLAN.md §10 step 3 requires at
    /// least one — without it, every challenger trivially "wins" and
    /// the auto-promote loop degenerates to "always promote".
    #[error("promotion rule must declare at least one mustBeatOn metric")]
    NoMustBeat,

    /// A metric id appears twice inside `mustBeatOn`.
    #[error("duplicate mustBeatOn metric {metric:?}")]
    DuplicateMustBeat {
        /// The clashing metric id.
        metric: String,
    },

    /// A metric id appears twice inside `mustNotRegressOn`.
    #[error("duplicate mustNotRegressOn metric {metric:?}")]
    DuplicateMustNotRegress {
        /// The clashing metric id.
        metric: String,
    },

    /// A must-beat entry has a negative or non-finite `delta`.
    #[error("mustBeatOn {metric:?} delta must be finite and ≥ 0, got {delta}")]
    BadDelta {
        /// The offending metric id.
        metric: String,
        /// The value read from the document.
        delta: f64,
    },

    /// A must-beat entry has a confidence outside `(0, 1)`.
    #[error("mustBeatOn {metric:?} confidence must be in (0, 1), got {confidence}")]
    BadConfidence {
        /// The offending metric id.
        metric: String,
        /// The value read from the document.
        confidence: f64,
    },

    /// A must-not-regress entry has a negative or non-finite
    /// `tolerance`.
    #[error("mustNotRegressOn {metric:?} tolerance must be finite and ≥ 0, got {tolerance}")]
    BadTolerance {
        /// The offending metric id.
        metric: String,
        /// The value read from the document.
        tolerance: f64,
    },

    /// `minEvalSize` is zero. An eval size floor of zero means any
    /// sample is trustworthy, which defeats the point.
    #[error("minEvalSize must be ≥ 1")]
    ZeroMinEvalSize,

    /// A metric id is empty.
    #[error("metric id is empty")]
    EmptyMetricId,
}

/// Validate a promotion rule's shape — it's the same kind of
/// structural check that `pipeline::validate` does for pipelines.
/// Metric-existence checks (every referenced metric must appear in
/// the paired eval set) live at the orchestrator layer, because this
/// crate doesn't load eval-set documents to cross-reference.
pub fn validate(rule: &PromotionRule) -> Result<(), PromotionValidationError> {
    if rule.schema_version != SCHEMA_VERSION {
        return Err(PromotionValidationError::SchemaVersion {
            found: rule.schema_version.clone(),
            expected: SCHEMA_VERSION,
        });
    }

    if rule.must_beat_on.is_empty() {
        return Err(PromotionValidationError::NoMustBeat);
    }

    if rule.min_eval_size == 0 {
        return Err(PromotionValidationError::ZeroMinEvalSize);
    }

    let mut seen_beat = HashSet::with_capacity(rule.must_beat_on.len());
    for mb in &rule.must_beat_on {
        if mb.metric.is_empty() {
            return Err(PromotionValidationError::EmptyMetricId);
        }
        if !seen_beat.insert(mb.metric.as_str()) {
            return Err(PromotionValidationError::DuplicateMustBeat {
                metric: mb.metric.clone(),
            });
        }
        if !mb.delta.is_finite() || mb.delta < 0.0 {
            return Err(PromotionValidationError::BadDelta {
                metric: mb.metric.clone(),
                delta: mb.delta,
            });
        }
        if !mb.confidence.is_finite() || mb.confidence <= 0.0 || mb.confidence >= 1.0 {
            return Err(PromotionValidationError::BadConfidence {
                metric: mb.metric.clone(),
                confidence: mb.confidence,
            });
        }
    }

    let mut seen_regress = HashSet::with_capacity(rule.must_not_regress_on.len());
    for mnr in &rule.must_not_regress_on {
        if mnr.metric.is_empty() {
            return Err(PromotionValidationError::EmptyMetricId);
        }
        if !seen_regress.insert(mnr.metric.as_str()) {
            return Err(PromotionValidationError::DuplicateMustNotRegress {
                metric: mnr.metric.clone(),
            });
        }
        if !mnr.tolerance.is_finite() || mnr.tolerance < 0.0 {
            return Err(PromotionValidationError::BadTolerance {
                metric: mnr.metric.clone(),
                tolerance: mnr.tolerance,
            });
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

/// Evaluate a promotion rule against champion/challenger score
/// matrices. See module docs for the statistical choices.
///
/// Reasons accumulate for every check — passes included — so the
/// audit pack gets the complete story, not just failures.
pub fn decide(
    rule: &PromotionRule,
    champion: &ScoreMatrix,
    challenger: &ScoreMatrix,
) -> PromotionDecision {
    let mut reasons: Vec<Reason> =
        Vec::with_capacity(rule.must_beat_on.len() + rule.must_not_regress_on.len() + 1);
    let mut has_failure = false;
    let mut has_insufficient = false;

    // --- Rule-level: min eval size ---------------------------------------
    // "Eval size" is the worst-case paired count across every metric the
    // rule references — taking the min makes the check conservative: one
    // under-sampled metric taints the decision.
    let referenced: Vec<&str> = rule
        .must_beat_on
        .iter()
        .map(|m| m.metric.as_str())
        .chain(rule.must_not_regress_on.iter().map(|m| m.metric.as_str()))
        .collect();

    let min_paired = if referenced.is_empty() {
        0
    } else {
        referenced
            .iter()
            .map(|m| paired_count(champion, challenger, m))
            .min()
            .unwrap_or(0)
    };

    if min_paired < rule.min_eval_size {
        reasons.push(Reason {
            metric: None,
            check: CheckKind::MinEvalSize {
                required: rule.min_eval_size,
            },
            outcome: CheckOutcome::Insufficient,
            detail: format!(
                "paired eval size {min_paired} < required {}; cannot decide",
                rule.min_eval_size
            ),
        });
        has_insufficient = true;
    } else {
        reasons.push(Reason {
            metric: None,
            check: CheckKind::MinEvalSize {
                required: rule.min_eval_size,
            },
            outcome: CheckOutcome::Passed,
            detail: format!("paired eval size {min_paired} ≥ {}", rule.min_eval_size),
        });
    }

    // --- Must-not-regress (point comparison) -----------------------------
    // Run before must-beat so the audit log puts safety first, which
    // is also how a reviewer scans the output.
    for mnr in &rule.must_not_regress_on {
        match paired_means(champion, challenger, &mnr.metric) {
            None => {
                reasons.push(Reason {
                    metric: Some(mnr.metric.clone()),
                    check: CheckKind::MustNotRegress {
                        tolerance: mnr.tolerance,
                    },
                    outcome: CheckOutcome::Insufficient,
                    detail: format!("no paired goldens for metric {:?}", mnr.metric),
                });
                has_insufficient = true;
            }
            Some((champ_mean, chall_mean, n)) => {
                let diff = chall_mean - champ_mean;
                if diff < -mnr.tolerance {
                    reasons.push(Reason {
                        metric: Some(mnr.metric.clone()),
                        check: CheckKind::MustNotRegress {
                            tolerance: mnr.tolerance,
                        },
                        outcome: CheckOutcome::Failed,
                        detail: format!(
                            "{}: challenger {:.4} vs champion {:.4} over {n} paired goldens — Δ {:+.4} exceeds tolerance {:.4}",
                            mnr.metric, chall_mean, champ_mean, diff, mnr.tolerance
                        ),
                    });
                    has_failure = true;
                } else {
                    reasons.push(Reason {
                        metric: Some(mnr.metric.clone()),
                        check: CheckKind::MustNotRegress {
                            tolerance: mnr.tolerance,
                        },
                        outcome: CheckOutcome::Passed,
                        detail: format!(
                            "{}: challenger {:.4} vs champion {:.4} over {n} paired goldens — Δ {:+.4} within tolerance {:.4}",
                            mnr.metric, chall_mean, champ_mean, diff, mnr.tolerance
                        ),
                    });
                }
            }
        }
    }

    // --- Must-beat (paired bootstrap) ------------------------------------
    for mb in &rule.must_beat_on {
        let diffs = paired_diffs(champion, challenger, &mb.metric);
        if diffs.is_empty() {
            reasons.push(Reason {
                metric: Some(mb.metric.clone()),
                check: CheckKind::MustBeat {
                    delta: mb.delta,
                    confidence: mb.confidence,
                },
                outcome: CheckOutcome::Insufficient,
                detail: format!("no paired goldens for metric {:?}", mb.metric),
            });
            has_insufficient = true;
            continue;
        }
        let (lower, upper) = bootstrap_ci(&diffs, mb.confidence, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED);
        let mean_diff: f64 = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let pct = mb.confidence * 100.0;

        if lower >= mb.delta {
            reasons.push(Reason {
                metric: Some(mb.metric.clone()),
                check: CheckKind::MustBeat {
                    delta: mb.delta,
                    confidence: mb.confidence,
                },
                outcome: CheckOutcome::Passed,
                detail: format!(
                    "{}: mean Δ {:+.4} over {} paired goldens, {pct:.0}% CI [{:+.4}, {:+.4}] — lower ≥ δ={:.4}",
                    mb.metric, mean_diff, diffs.len(), lower, upper, mb.delta
                ),
            });
        } else {
            reasons.push(Reason {
                metric: Some(mb.metric.clone()),
                check: CheckKind::MustBeat {
                    delta: mb.delta,
                    confidence: mb.confidence,
                },
                outcome: CheckOutcome::Failed,
                detail: format!(
                    "{}: mean Δ {:+.4} over {} paired goldens, {pct:.0}% CI [{:+.4}, {:+.4}] — lower < δ={:.4}",
                    mb.metric, mean_diff, diffs.len(), lower, upper, mb.delta
                ),
            });
            has_failure = true;
        }
    }

    // --- Fold outcomes ---------------------------------------------------
    // Hard failure wins over insufficient data: evidence of regression is
    // more decisive than absence of evidence elsewhere. This is the
    // conservative fold and matches how a compliance reviewer reads it.
    let decision = if has_failure {
        PromotionDecision::Reject { reasons }
    } else if has_insufficient {
        PromotionDecision::NeedsReview { reasons }
    } else {
        PromotionDecision::Promote { reasons }
    };
    let label = match &decision {
        PromotionDecision::Promote { .. } => "promote",
        PromotionDecision::Reject { .. } => "reject",
        PromotionDecision::NeedsReview { .. } => "needs_review",
    };
    metrics::counter!("crucible_promotions_total", "decision" => label).increment(1);
    decision
}

// ---------------------------------------------------------------------------
// Internals — paired scoring + deterministic bootstrap
// ---------------------------------------------------------------------------

fn paired_count(champion: &ScoreMatrix, challenger: &ScoreMatrix, metric: &str) -> usize {
    let (Some(ch), Some(cl)) = (champion.0.get(metric), challenger.0.get(metric)) else {
        return 0;
    };
    ch.0.keys().filter(|g| cl.0.contains_key(*g)).count()
}

fn paired_diffs(champion: &ScoreMatrix, challenger: &ScoreMatrix, metric: &str) -> Vec<f64> {
    let (Some(ch), Some(cl)) = (champion.0.get(metric), challenger.0.get(metric)) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(ch.0.len().min(cl.0.len()));
    for (gid, ch_score) in &ch.0 {
        if let Some(cl_score) = cl.0.get(gid) {
            out.push(cl_score - ch_score);
        }
    }
    out
}

fn paired_means(
    champion: &ScoreMatrix,
    challenger: &ScoreMatrix,
    metric: &str,
) -> Option<(f64, f64, usize)> {
    let (Some(ch), Some(cl)) = (champion.0.get(metric), challenger.0.get(metric)) else {
        return None;
    };
    let (mut ch_sum, mut cl_sum, mut n) = (0.0_f64, 0.0_f64, 0_usize);
    for (gid, ch_score) in &ch.0 {
        if let Some(cl_score) = cl.0.get(gid) {
            ch_sum += ch_score;
            cl_sum += cl_score;
            n += 1;
        }
    }
    if n == 0 {
        None
    } else {
        Some((ch_sum / n as f64, cl_sum / n as f64, n))
    }
}

/// Paired-bootstrap two-sided CI on the mean of `diffs`.
///
/// Returns `(lower, upper)` at level `confidence` — e.g. `0.95` gives
/// the 2.5th / 97.5th percentiles of the resampled means.
fn bootstrap_ci(diffs: &[f64], confidence: f64, samples: usize, seed: u64) -> (f64, f64) {
    let n = diffs.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = SplitMix64::new(seed);
    let mut means: Vec<f64> = Vec::with_capacity(samples);
    for _ in 0..samples {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            sum += diffs[rng.gen_index(n)];
        }
        means.push(sum / n as f64);
    }
    // NaN-safe sort: any NaN in the input would have poisoned a resample
    // mean, and partial_cmp returns None on NaN — treat those as Equal so
    // sort is total. The audit pack won't see NaN in practice because the
    // eval runner is supposed to reject non-finite scores upstream.
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let alpha = 1.0 - confidence;
    let lower_idx = ((alpha / 2.0) * samples as f64).floor() as usize;
    let upper_idx = (((1.0 - alpha / 2.0) * samples as f64).ceil() as usize).saturating_sub(1);
    let upper_idx = upper_idx.min(samples - 1);
    (means[lower_idx], means[upper_idx])
}

/// SplitMix64 — a small deterministic PRNG. Fine for bootstrap
/// resampling (we're not doing cryptography) and keeps `crucible-core`
/// from pulling in a `rand` dependency for one use.
struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn gen_index(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rule_yaml() -> &'static str {
        r#"
schemaVersion: "1.0"
mustBeatOn:
  - metric: categoryExactMatch
    delta: 0.01
    confidence: 0.95
mustNotRegressOn:
  - metric: helpfulness
    tolerance: 0.2
minEvalSize: 20
onWin:
  action: promote
onLose:
  action: notify
  channel: support-ml-owners
"#
    }

    fn rule() -> PromotionRule {
        PromotionRule::from_yaml(rule_yaml()).expect("parses")
    }

    /// Build a ScoreMatrix from a flat list of (metric, golden_id, score).
    fn matrix(entries: &[(&str, &str, f64)]) -> ScoreMatrix {
        let mut outer: BTreeMap<String, MetricScores> = BTreeMap::new();
        for (m, g, s) in entries {
            outer
                .entry((*m).to_string())
                .or_default()
                .0
                .insert((*g).to_string(), *s);
        }
        ScoreMatrix(outer)
    }

    /// 20 paired goldens on two metrics. Challenger beats champion by
    /// a stable 0.05 on categoryExactMatch and stays within 0.05 on
    /// helpfulness. Designed so the default rule should Promote.
    fn paired_matrices_promote() -> (ScoreMatrix, ScoreMatrix) {
        let mut champ = Vec::new();
        let mut chall = Vec::new();
        for i in 0..20 {
            let gid = format!("g{i:03}");
            let base_cat = 0.80 + (i as f64) * 0.005;
            champ.push(("categoryExactMatch", gid.clone(), base_cat));
            chall.push(("categoryExactMatch", gid.clone(), base_cat + 0.05));
            let base_help = 3.5 + ((i % 3) as f64) * 0.1;
            champ.push(("helpfulness", gid.clone(), base_help));
            chall.push(("helpfulness", gid, base_help - 0.05));
        }
        (
            matrix(
                &champ
                    .iter()
                    .map(|(m, g, s)| (*m, g.as_str(), *s))
                    .collect::<Vec<_>>(),
            ),
            matrix(
                &chall
                    .iter()
                    .map(|(m, g, s)| (*m, g.as_str(), *s))
                    .collect::<Vec<_>>(),
            ),
        )
    }

    // ---- parse / validate ----

    #[test]
    fn rule_roundtrips_through_yaml() {
        let r = rule();
        assert_eq!(r.schema_version, "1.0");
        assert_eq!(r.must_beat_on.len(), 1);
        assert_eq!(r.must_not_regress_on.len(), 1);
        assert_eq!(r.min_eval_size, 20);
        let dumped = r.to_yaml().unwrap();
        let r2 = PromotionRule::from_yaml(&dumped).unwrap();
        assert_eq!(r, r2);
    }

    #[test]
    fn valid_rule_passes_validation() {
        assert_eq!(validate(&rule()), Ok(()));
    }

    #[test]
    fn rejects_bad_schema_version() {
        let mut r = rule();
        r.schema_version = "0.9".into();
        assert!(matches!(
            validate(&r),
            Err(PromotionValidationError::SchemaVersion { .. })
        ));
    }

    #[test]
    fn rejects_empty_must_beat() {
        let mut r = rule();
        r.must_beat_on.clear();
        assert_eq!(validate(&r), Err(PromotionValidationError::NoMustBeat));
    }

    #[test]
    fn rejects_zero_min_eval_size() {
        let mut r = rule();
        r.min_eval_size = 0;
        assert_eq!(validate(&r), Err(PromotionValidationError::ZeroMinEvalSize));
    }

    #[test]
    fn rejects_duplicate_must_beat_metric() {
        let mut r = rule();
        r.must_beat_on.push(r.must_beat_on[0].clone());
        assert!(matches!(
            validate(&r),
            Err(PromotionValidationError::DuplicateMustBeat { .. })
        ));
    }

    #[test]
    fn rejects_negative_delta() {
        let mut r = rule();
        r.must_beat_on[0].delta = -0.01;
        assert!(matches!(
            validate(&r),
            Err(PromotionValidationError::BadDelta { .. })
        ));
    }

    #[test]
    fn rejects_out_of_range_confidence() {
        let mut r = rule();
        r.must_beat_on[0].confidence = 1.5;
        assert!(matches!(
            validate(&r),
            Err(PromotionValidationError::BadConfidence { .. })
        ));
    }

    #[test]
    fn rejects_negative_tolerance() {
        let mut r = rule();
        r.must_not_regress_on[0].tolerance = -0.1;
        assert!(matches!(
            validate(&r),
            Err(PromotionValidationError::BadTolerance { .. })
        ));
    }

    // ---- decide: the five scenarios from the design doc ----

    #[test]
    fn clean_win_promotes() {
        let (champ, chall) = paired_matrices_promote();
        match decide(&rule(), &champ, &chall) {
            PromotionDecision::Promote { reasons } => {
                let outcomes: Vec<CheckOutcome> = reasons.iter().map(|r| r.outcome).collect();
                assert!(outcomes.iter().all(|o| *o == CheckOutcome::Passed));
            }
            other => panic!("expected Promote, got {other:?}"),
        }
    }

    #[test]
    fn clean_loss_rejects() {
        // Challenger is worse on categoryExactMatch by 0.02 everywhere.
        let (champ, mut chall) = paired_matrices_promote();
        for (gid, s) in chall.0.get_mut("categoryExactMatch").unwrap().0.iter_mut() {
            let champ_score = champ.0["categoryExactMatch"].0[gid];
            *s = champ_score - 0.02;
        }
        let d = decide(&rule(), &champ, &chall);
        match d {
            PromotionDecision::Reject { reasons } => {
                let beat_outcome = reasons
                    .iter()
                    .find(|r| matches!(r.check, CheckKind::MustBeat { .. }))
                    .map(|r| r.outcome);
                assert_eq!(beat_outcome, Some(CheckOutcome::Failed));
            }
            other => panic!("expected Reject, got {other:?}"),
        }
    }

    /// Safety-critical: challenger beats on categoryExactMatch by a lot
    /// but regresses on the guardrail. Must reject.
    #[test]
    fn guardrail_trip_rejects_even_when_must_beat_passes() {
        let (champ, mut chall) = paired_matrices_promote();
        // Tank helpfulness by 0.5 everywhere — well past the 0.2
        // tolerance.
        for (gid, s) in chall.0.get_mut("helpfulness").unwrap().0.iter_mut() {
            let champ_score = champ.0["helpfulness"].0[gid];
            *s = champ_score - 0.5;
        }
        match decide(&rule(), &champ, &chall) {
            PromotionDecision::Reject { reasons } => {
                let regress_outcome = reasons
                    .iter()
                    .find(|r| matches!(r.check, CheckKind::MustNotRegress { .. }))
                    .map(|r| r.outcome);
                assert_eq!(regress_outcome, Some(CheckOutcome::Failed));
            }
            other => panic!("expected Reject on guardrail trip, got {other:?}"),
        }
    }

    #[test]
    fn below_min_eval_size_is_needs_review() {
        // Only 5 paired goldens against a min of 20.
        let mut r = rule();
        r.min_eval_size = 20;
        let (mut champ, mut chall) = paired_matrices_promote();
        for m in ["categoryExactMatch", "helpfulness"] {
            let champ_map = &mut champ.0.get_mut(m).unwrap().0;
            let chall_map = &mut chall.0.get_mut(m).unwrap().0;
            let keep: Vec<String> = champ_map.keys().take(5).cloned().collect();
            champ_map.retain(|k, _| keep.contains(k));
            chall_map.retain(|k, _| keep.contains(k));
        }
        match decide(&r, &champ, &chall) {
            PromotionDecision::NeedsReview { reasons } => {
                let min_outcome = reasons
                    .iter()
                    .find(|r| matches!(r.check, CheckKind::MinEvalSize { .. }))
                    .map(|r| r.outcome);
                assert_eq!(min_outcome, Some(CheckOutcome::Insufficient));
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }
    }

    /// Challenger is nominally ahead by 0.003 — below the 0.01 delta.
    /// The CI lower bound will be well under delta too. Rule requires
    /// `lower ≥ delta`; must reject on lack of evidence.
    #[test]
    fn confidence_bound_unmet_rejects() {
        let (champ, mut chall) = paired_matrices_promote();
        for (gid, s) in chall.0.get_mut("categoryExactMatch").unwrap().0.iter_mut() {
            let champ_score = champ.0["categoryExactMatch"].0[gid];
            *s = champ_score + 0.003;
        }
        match decide(&rule(), &champ, &chall) {
            PromotionDecision::Reject { reasons } => {
                let beat = reasons
                    .iter()
                    .find(|r| matches!(r.check, CheckKind::MustBeat { .. }))
                    .unwrap();
                assert_eq!(beat.outcome, CheckOutcome::Failed);
                assert!(
                    beat.detail.contains("lower < δ"),
                    "detail should explain the CI miss, got: {}",
                    beat.detail
                );
            }
            other => panic!("expected Reject on CI miss, got {other:?}"),
        }
    }

    // ---- determinism ----

    #[test]
    fn decide_is_byte_reproducible() {
        // Audit packs need byte-equal reruns. Two calls, identical
        // inputs — identical reasons (same detail strings, same CI
        // bounds).
        let (champ, chall) = paired_matrices_promote();
        let a = decide(&rule(), &champ, &chall);
        let b = decide(&rule(), &champ, &chall);
        assert_eq!(a, b);
    }

    #[test]
    fn insufficient_plus_failure_folds_to_reject() {
        // Hard failure on must-beat AND a metric with zero paired
        // goldens. Reject wins — evidence of failure beats absence of
        // evidence.
        let mut r = rule();
        r.must_beat_on.push(MustBeat {
            metric: "ghost".into(),
            delta: 0.01,
            confidence: 0.95,
        });
        let (champ, mut chall) = paired_matrices_promote();
        for (gid, s) in chall.0.get_mut("categoryExactMatch").unwrap().0.iter_mut() {
            let champ_score = champ.0["categoryExactMatch"].0[gid];
            *s = champ_score - 0.05;
        }
        assert!(matches!(
            decide(&r, &champ, &chall),
            PromotionDecision::Reject { .. }
        ));
    }
}
