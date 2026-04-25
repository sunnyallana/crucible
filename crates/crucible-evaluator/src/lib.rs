//! Local eval-operator execution + a [`LocalEvalDriver`] that plugs
//! into [`crucible_loop::EvalDriver`].
//!
//! # What this crate is
//!
//! The "challenger scoring" half of the closed loop. Given an
//! [`EvalSet`] + a per-golden map of candidate outputs, the driver
//! runs each declared metric and produces a [`ScoreMatrix`] that
//! [`crucible_core::promotion::decide`] can compare against the
//! champion.
//!
//! # What this crate is NOT
//!
//! It does not run inference — turning a trained model into
//! candidate outputs is the trainer/inference worker's job (Phase 1
//! / Phase 7). The driver takes outputs as an input. That keeps
//! eval execution CPU-only and deterministic — important for the
//! audit-pack byte-reproducibility guarantee that the orchestrator
//! relies on.
//!
//! # Operators shipped today
//!
//! Production-grade implementations:
//!
//! * **ExactMatch** — string equality on a named field of the
//!   candidate vs the golden's expected. Optional case-insensitive
//!   compare. Returns 1.0 for match, 0.0 otherwise.
//! * **SetMembership** — candidate value at `on` is one of the
//!   elements listed under `on` in the expected payload. 1.0/0.0.
//! * **Regex** — candidate value at `on` matches the compiled
//!   regex. 1.0/0.0. Regex compilation is cached per-metric per-
//!   driver-construction so per-golden cost is just the match.
//! * **ToolCallMatch** — candidate's tool-call sequence (array of
//!   `{name, args}` objects) matches the expected sequence by
//!   name. Optional `match_args=true` adds args equality.
//! * **Rouge** — `rouge-1`, `rouge-2`, `rouge-l` F1 over tokenized
//!   text. Multiset-clipped n-gram overlap for N-variants;
//!   length-of-LCS for L-variant. Tokenizer is lowercase +
//!   whitespace split — deterministic, no language model. Uses an
//!   `on` field selector or pulls from the JSON value at root.
//! * **Bleu** — sentence-level BLEU-4, canonical (no smoothing).
//!   Geometric mean of n-gram precisions for n=1..4 × brevity
//!   penalty. Disjoint candidate/reference (any computed order
//!   with zero overlap) collapses to 0.0 — that's a loud, correct
//!   signal to the operator. Smoothing variants land later as
//!   `Metric::Bleu { smoothing, .. }` without breaking the
//!   default.
//!
//! Operators we know exist but **don't run yet** — they need
//! infrastructure that doesn't ship in this slice:
//!
//! * `EmbeddingSimilarity` — needs an embedding worker.
//! * `LlmJudge` — needs an LLM (local server, paid API, or both).
//! * `BertScore` — needs a BERT-family scoring model.
//!
//! These three variants return [`EvalOpError::Unimplemented`] from
//! [`BoundOp::execute`]. The driver surfaces that as an
//! `EvalDriverError` so the loop fails closed — better than silently
//! scoring 0.0 or 1.0 when the metric is supposed to be guarding
//! against drift.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use async_trait::async_trait;
use crucible_core::eval::{EvalSet, Golden, Metric};
use crucible_core::promotion::{MetricScores, ScoreMatrix};
use crucible_loop::{EvalDriver, EvalDriverError, TrainedModel};
use regex::Regex;
use serde_json::Value;
use thiserror::Error;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Per-operator errors. Bubble up to the driver as
/// [`EvalDriverError`] when surfaced to the loop.
#[derive(Debug, Error, PartialEq)]
pub enum EvalOpError {
    /// The operator needs a feature this build doesn't carry. Loop
    /// treats this as a fail-closed signal — better to refuse to
    /// score than score wrong.
    #[error("metric operator {kind:?} not implemented in this build")]
    Unimplemented {
        /// Operator label — `"llmJudge"`, `"embeddingSimilarity"`, etc.
        kind: &'static str,
    },

    /// The expected or candidate payload was missing a required field.
    #[error("metric {metric:?}: field {field:?} missing on {side}")]
    MissingField {
        /// Metric id from the eval set.
        metric: String,
        /// JSON field that was looked up.
        field: String,
        /// `"expected"` or `"candidate"`.
        side: &'static str,
    },

    /// The expected or candidate payload had a field of the wrong type.
    #[error("metric {metric:?}: field {field:?} on {side} expected {wanted}, got {actual}")]
    WrongType {
        /// Metric id.
        metric: String,
        /// Field that was wrong.
        field: String,
        /// `"expected"` or `"candidate"`.
        side: &'static str,
        /// Type the operator wanted.
        wanted: &'static str,
        /// Type actually present.
        actual: &'static str,
    },

    /// Regex pattern failed to compile.
    #[error("metric {metric:?}: regex {pattern:?} failed to compile: {detail}")]
    BadRegex {
        /// Metric id.
        metric: String,
        /// Pattern that failed.
        pattern: String,
        /// Compiler error message.
        detail: String,
    },

    /// `Metric::Rouge.variant` wasn't one of the recognised forms.
    #[error("metric {metric:?}: ROUGE variant {variant:?} not supported (expected rouge-1 / rouge-2 / rouge-l)")]
    BadRougeVariant {
        /// Metric id.
        metric: String,
        /// Variant value seen.
        variant: String,
    },

    /// No candidate output supplied for a golden the eval set
    /// references. Distinct from MissingField — this is the
    /// orchestrator wiring being off, not the payload shape.
    #[error("no candidate output supplied for golden {golden:?}")]
    NoCandidate {
        /// Golden id.
        golden: String,
    },

    /// Golden references a metric id that isn't in the set's catalog.
    #[error("golden {golden:?} references unknown metric {metric:?}")]
    UnknownMetric {
        /// Golden id.
        golden: String,
        /// Missing metric id.
        metric: String,
    },
}

// ---------------------------------------------------------------------------
// Operator dispatcher
// ---------------------------------------------------------------------------

/// Operator binding — one per `Metric` variant the driver knows
/// how to execute. Holds any per-metric pre-computed state (compiled
/// regex, etc.) so per-golden cost stays low.
#[derive(Debug)]
enum BoundOp {
    ExactMatch {
        on: String,
        case_insensitive: bool,
    },
    SetMembership {
        on: String,
    },
    Regex {
        on: String,
        compiled: Regex,
    },
    ToolCallMatch {
        match_args: bool,
    },
    Rouge {
        /// `None` = read root. `Some` = look up this field.
        on: Option<String>,
        variant: RougeVariant,
    },
    Bleu {
        /// `None` = read root. `Some` = look up this field.
        on: Option<String>,
    },
    /// Anything we don't yet execute — kept so the driver can fail
    /// closed at score time rather than at construction.
    Unimplemented(&'static str),
}

/// Which ROUGE flavour the operator runs. We accept the canonical
/// short forms (`rouge-1`, `rouge-2`, `rouge-l`) plus their
/// case-insensitive variants. Anything else binds to
/// [`EvalOpError::BadRougeVariant`].
#[derive(Debug, Clone, Copy)]
enum RougeVariant {
    /// Unigram F1.
    N1,
    /// Bigram F1.
    N2,
    /// Longest common subsequence F1.
    L,
}

impl RougeVariant {
    fn parse(metric_id: &str, raw: &str) -> Result<Self, EvalOpError> {
        match raw.to_ascii_lowercase().as_str() {
            "rouge-1" | "rouge1" | "r1" => Ok(RougeVariant::N1),
            "rouge-2" | "rouge2" | "r2" => Ok(RougeVariant::N2),
            "rouge-l" | "rougel" | "rl" => Ok(RougeVariant::L),
            _ => Err(EvalOpError::BadRougeVariant {
                metric: metric_id.to_string(),
                variant: raw.to_string(),
            }),
        }
    }
}

impl BoundOp {
    fn bind(metric_id: &str, m: &Metric) -> Result<Self, EvalOpError> {
        Ok(match m {
            Metric::ExactMatch {
                on,
                case_insensitive,
            } => BoundOp::ExactMatch {
                on: on.clone(),
                case_insensitive: case_insensitive.unwrap_or(false),
            },
            Metric::SetMembership { on } => BoundOp::SetMembership { on: on.clone() },
            Metric::Regex { on, pattern } => {
                let compiled = Regex::new(pattern).map_err(|e| EvalOpError::BadRegex {
                    metric: metric_id.to_string(),
                    pattern: pattern.clone(),
                    detail: e.to_string(),
                })?;
                BoundOp::Regex {
                    on: on.clone(),
                    compiled,
                }
            }
            Metric::ToolCallMatch { match_args } => BoundOp::ToolCallMatch {
                match_args: match_args.unwrap_or(false),
            },
            Metric::Rouge {
                variant,
                on,
                threshold: _,
            } => BoundOp::Rouge {
                on: on.clone(),
                variant: RougeVariant::parse(metric_id, variant)?,
            },
            Metric::Bleu { on, threshold: _ } => BoundOp::Bleu { on: on.clone() },
            Metric::EmbeddingSimilarity { .. } => BoundOp::Unimplemented("embeddingSimilarity"),
            Metric::LlmJudge { .. } => BoundOp::Unimplemented("llmJudge"),
            Metric::BertScore { .. } => BoundOp::Unimplemented("bertScore"),
        })
    }

    fn execute(
        &self,
        metric_id: &str,
        expected: &Value,
        candidate: &Value,
    ) -> Result<f64, EvalOpError> {
        match self {
            BoundOp::ExactMatch {
                on,
                case_insensitive,
            } => exact_match(metric_id, expected, candidate, on, *case_insensitive),
            BoundOp::SetMembership { on } => set_membership(metric_id, expected, candidate, on),
            BoundOp::Regex { on, compiled } => regex_match(metric_id, candidate, on, compiled),
            BoundOp::ToolCallMatch { match_args } => {
                tool_call_match(metric_id, expected, candidate, *match_args)
            }
            BoundOp::Rouge { on, variant } => {
                rouge_metric(metric_id, expected, candidate, on.as_deref(), *variant)
            }
            BoundOp::Bleu { on } => bleu_metric(metric_id, expected, candidate, on.as_deref()),
            BoundOp::Unimplemented(kind) => Err(EvalOpError::Unimplemented { kind }),
        }
    }
}

// ---------------------------------------------------------------------------
// Operator implementations
// ---------------------------------------------------------------------------

fn exact_match(
    metric_id: &str,
    expected: &Value,
    candidate: &Value,
    on: &str,
    case_insensitive: bool,
) -> Result<f64, EvalOpError> {
    let exp = field_str(metric_id, expected, on, "expected")?;
    let cand = field_str(metric_id, candidate, on, "candidate")?;
    let matched = if case_insensitive {
        exp.eq_ignore_ascii_case(cand)
    } else {
        exp == cand
    };
    Ok(if matched { 1.0 } else { 0.0 })
}

fn set_membership(
    metric_id: &str,
    expected: &Value,
    candidate: &Value,
    on: &str,
) -> Result<f64, EvalOpError> {
    // `expected[on]` is the legal-set; `candidate[on]` is the value.
    let set = field(expected, on).ok_or_else(|| EvalOpError::MissingField {
        metric: metric_id.to_string(),
        field: on.to_string(),
        side: "expected",
    })?;
    let arr = set.as_array().ok_or_else(|| EvalOpError::WrongType {
        metric: metric_id.to_string(),
        field: on.to_string(),
        side: "expected",
        wanted: "array",
        actual: type_name(set),
    })?;
    let cand = field_str(metric_id, candidate, on, "candidate")?;
    let in_set = arr
        .iter()
        .filter_map(|v| v.as_str())
        .any(|allowed| allowed == cand);
    Ok(if in_set { 1.0 } else { 0.0 })
}

fn regex_match(
    metric_id: &str,
    candidate: &Value,
    on: &str,
    compiled: &Regex,
) -> Result<f64, EvalOpError> {
    let cand = field_str(metric_id, candidate, on, "candidate")?;
    Ok(if compiled.is_match(cand) { 1.0 } else { 0.0 })
}

fn tool_call_match(
    metric_id: &str,
    expected: &Value,
    candidate: &Value,
    match_args: bool,
) -> Result<f64, EvalOpError> {
    let exp = expected.as_array().ok_or_else(|| EvalOpError::WrongType {
        metric: metric_id.to_string(),
        field: "<root>".into(),
        side: "expected",
        wanted: "array of tool-call objects",
        actual: type_name(expected),
    })?;
    let cand = candidate.as_array().ok_or_else(|| EvalOpError::WrongType {
        metric: metric_id.to_string(),
        field: "<root>".into(),
        side: "candidate",
        wanted: "array of tool-call objects",
        actual: type_name(candidate),
    })?;
    if exp.len() != cand.len() {
        return Ok(0.0);
    }
    for (e, c) in exp.iter().zip(cand.iter()) {
        let e_name = field_str(metric_id, e, "name", "expected")?;
        let c_name = field_str(metric_id, c, "name", "candidate")?;
        if e_name != c_name {
            return Ok(0.0);
        }
        if match_args {
            // Args are opaque JSON — equality is structural. serde_json::Value
            // implements PartialEq element-wise.
            let e_args = e.get("args");
            let c_args = c.get("args");
            if e_args != c_args {
                return Ok(0.0);
            }
        }
    }
    Ok(1.0)
}

// ---------------------------------------------------------------------------
// ROUGE + BLEU
// ---------------------------------------------------------------------------

fn rouge_metric(
    metric_id: &str,
    expected: &Value,
    candidate: &Value,
    on: Option<&str>,
    variant: RougeVariant,
) -> Result<f64, EvalOpError> {
    let exp = text_field(metric_id, expected, on, "expected")?;
    let cand = text_field(metric_id, candidate, on, "candidate")?;
    let exp_tokens = tokenize(exp);
    let cand_tokens = tokenize(cand);
    Ok(match variant {
        RougeVariant::N1 => rouge_n_f1(&cand_tokens, &exp_tokens, 1),
        RougeVariant::N2 => rouge_n_f1(&cand_tokens, &exp_tokens, 2),
        RougeVariant::L => rouge_l_f1(&cand_tokens, &exp_tokens),
    })
}

fn bleu_metric(
    metric_id: &str,
    expected: &Value,
    candidate: &Value,
    on: Option<&str>,
) -> Result<f64, EvalOpError> {
    let exp = text_field(metric_id, expected, on, "expected")?;
    let cand = text_field(metric_id, candidate, on, "candidate")?;
    let exp_tokens = tokenize(exp);
    let cand_tokens = tokenize(cand);
    Ok(bleu_4(&cand_tokens, &exp_tokens))
}

/// Tokenize: lowercase + split on Unicode whitespace. Deterministic;
/// no language model, no stemming. Matches the simple convention
/// used by the standard `rouge_score` Python library.
fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split_whitespace()
        .map(|w| w.to_string())
        .collect()
}

/// ROUGE-N F1 — n-gram-overlap-based F1 between candidate and reference.
/// Multisets matter: a candidate that repeats a unigram only gets credit
/// up to the count present in the reference (clipped overlap).
fn rouge_n_f1(candidate: &[String], reference: &[String], n: usize) -> f64 {
    if candidate.len() < n || reference.len() < n {
        return 0.0;
    }
    let cand_grams = ngrams(candidate, n);
    let ref_grams = ngrams(reference, n);
    let overlap = clipped_overlap(&cand_grams, &ref_grams);
    if cand_grams.is_empty() || ref_grams.is_empty() {
        return 0.0;
    }
    let recall = overlap as f64 / ref_grams.len() as f64;
    let precision = overlap as f64 / cand_grams.len() as f64;
    if recall + precision <= 0.0 {
        return 0.0;
    }
    2.0 * recall * precision / (recall + precision)
}

/// ROUGE-L F1 — longest common subsequence based F1.
fn rouge_l_f1(candidate: &[String], reference: &[String]) -> f64 {
    if candidate.is_empty() || reference.is_empty() {
        return 0.0;
    }
    let lcs = lcs_len(candidate, reference) as f64;
    let precision = lcs / candidate.len() as f64;
    let recall = lcs / reference.len() as f64;
    if recall + precision <= 0.0 {
        return 0.0;
    }
    2.0 * recall * precision / (recall + precision)
}

/// BLEU-4 — sentence-level BLEU, canonical (no smoothing). Each
/// n=1..4 contributes an n-gram precision. Orders the candidate is
/// too short for are skipped (e.g. a 3-token candidate has no
/// 4-grams). When a computed order has *zero* clipped overlap,
/// BLEU collapses to 0.0 — that's the canonical behaviour and
/// matches operator intuition that disjoint candidate/reference
/// pairs score zero. Smoothing variants (Chen-Cherry, Lin-Och)
/// inflate that floor; for eval-set authoring where the operator
/// ought to see a "this candidate has no overlap" failure clearly,
/// no-smoothing is the right default. Future variants can land as
/// `Metric::Bleu { smoothing: ... }` without breaking this default.
fn bleu_4(candidate: &[String], reference: &[String]) -> f64 {
    if candidate.is_empty() || reference.is_empty() {
        return 0.0;
    }
    let mut log_precisions: Vec<f64> = Vec::with_capacity(4);
    for n in 1..=4 {
        if candidate.len() < n {
            // Order entirely unavailable on the candidate side; skip.
            continue;
        }
        let cand_grams = ngrams(candidate, n);
        if cand_grams.is_empty() {
            continue;
        }
        let ref_grams = ngrams(reference, n);
        let overlap = clipped_overlap(&cand_grams, &ref_grams);
        if overlap == 0 {
            // Canonical BLEU collapses to 0 when any computed order
            // has zero matches — geometric-mean-of-zeros is 0.
            return 0.0;
        }
        log_precisions.push((overlap as f64 / cand_grams.len() as f64).ln());
    }
    if log_precisions.is_empty() {
        return 0.0;
    }
    let geom_mean = (log_precisions.iter().sum::<f64>() / log_precisions.len() as f64).exp();
    brevity_penalty(candidate.len(), reference.len()) * geom_mean
}

fn brevity_penalty(c: usize, r: usize) -> f64 {
    if c == 0 {
        return 0.0;
    }
    if c >= r {
        1.0
    } else {
        (1.0 - r as f64 / c as f64).exp()
    }
}

fn ngrams(tokens: &[String], n: usize) -> Vec<Vec<String>> {
    if tokens.len() < n {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tokens.len() - n + 1);
    for i in 0..=(tokens.len() - n) {
        out.push(tokens[i..i + n].to_vec());
    }
    out
}

/// Clipped multiset overlap: each n-gram in the candidate counts
/// up to `reference.count(gram)` times. Standard ROUGE / BLEU
/// definition.
fn clipped_overlap(cand: &[Vec<String>], reference: &[Vec<String>]) -> usize {
    use std::collections::BTreeMap;
    let mut ref_counts: BTreeMap<&[String], usize> = BTreeMap::new();
    for g in reference {
        *ref_counts.entry(g.as_slice()).or_insert(0) += 1;
    }
    let mut cand_counts: BTreeMap<&[String], usize> = BTreeMap::new();
    for g in cand {
        *cand_counts.entry(g.as_slice()).or_insert(0) += 1;
    }
    let mut total = 0;
    for (gram, c_count) in &cand_counts {
        if let Some(r_count) = ref_counts.get(gram) {
            total += (*c_count).min(*r_count);
        }
    }
    total
}

/// Length of the longest common subsequence. O(n·m) DP — fine for
/// ROUGE-L on sentence-length inputs (<10K tokens). Uses two rows
/// to keep memory O(min(n, m)).
fn lcs_len(a: &[String], b: &[String]) -> usize {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut prev = vec![0usize; b.len() + 1];
    let mut curr = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            curr[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1] + 1
            } else {
                prev[j].max(curr[j - 1])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
        // curr is now stale (swapped to prev); reset to 0s.
        curr.iter_mut().for_each(|x| *x = 0);
    }
    prev[b.len()]
}

/// Pull a string from `v` — either at root (when `on` is None) or
/// at the named field. Surfaces the standard MissingField/WrongType
/// errors so failure modes match the rest of the operator suite.
fn text_field<'a>(
    metric_id: &str,
    v: &'a Value,
    on: Option<&str>,
    side: &'static str,
) -> Result<&'a str, EvalOpError> {
    match on {
        Some(name) => field_str(metric_id, v, name, side),
        None => v.as_str().ok_or_else(|| EvalOpError::WrongType {
            metric: metric_id.to_string(),
            field: "<root>".into(),
            side,
            wanted: "string",
            actual: type_name(v),
        }),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn field<'a>(v: &'a Value, name: &str) -> Option<&'a Value> {
    v.get(name)
}

fn field_str<'a>(
    metric_id: &str,
    v: &'a Value,
    name: &str,
    side: &'static str,
) -> Result<&'a str, EvalOpError> {
    let f = field(v, name).ok_or_else(|| EvalOpError::MissingField {
        metric: metric_id.to_string(),
        field: name.to_string(),
        side,
    })?;
    f.as_str().ok_or_else(|| EvalOpError::WrongType {
        metric: metric_id.to_string(),
        field: name.to_string(),
        side,
        wanted: "string",
        actual: type_name(f),
    })
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// ---------------------------------------------------------------------------
// LocalEvalDriver
// ---------------------------------------------------------------------------

/// Eval driver that runs the shipped operators against caller-supplied
/// candidate outputs. Plugs into [`crucible_loop::EvalDriver`].
#[derive(Debug)]
pub struct LocalEvalDriver {
    eval_set: EvalSet,
    candidate_outputs: BTreeMap<String, Value>,
    bound: BTreeMap<String, BoundOp>,
}

impl LocalEvalDriver {
    /// Construct from an [`EvalSet`] plus a `golden_id → candidate output`
    /// map. Compiles regexes and binds operators eagerly so
    /// [`EvalDriver::score`] hot-paths only do dispatch + match.
    pub fn new(
        eval_set: EvalSet,
        candidate_outputs: BTreeMap<String, Value>,
    ) -> Result<Self, EvalOpError> {
        let mut bound: BTreeMap<String, BoundOp> = BTreeMap::new();
        for (mid, m) in &eval_set.metrics {
            bound.insert(mid.clone(), BoundOp::bind(mid, m)?);
        }
        Ok(Self {
            eval_set,
            candidate_outputs,
            bound,
        })
    }

    fn metrics_for<'a>(&'a self, golden: &'a Golden) -> Vec<&'a String> {
        if golden.metrics.is_empty() {
            // "Empty means score against every metric in the set."
            self.eval_set.metrics.keys().collect()
        } else {
            golden.metrics.iter().collect()
        }
    }
}

#[async_trait]
impl EvalDriver for LocalEvalDriver {
    async fn score(&mut self, _model: &TrainedModel) -> Result<ScoreMatrix, EvalDriverError> {
        let mut out: BTreeMap<String, MetricScores> = BTreeMap::new();
        for golden in &self.eval_set.goldens {
            let candidate =
                self.candidate_outputs
                    .get(&golden.id)
                    .ok_or_else(|| EvalDriverError {
                        reason: EvalOpError::NoCandidate {
                            golden: golden.id.clone(),
                        }
                        .to_string(),
                    })?;
            for metric_id in self.metrics_for(golden) {
                let op = self.bound.get(metric_id).ok_or_else(|| EvalDriverError {
                    reason: EvalOpError::UnknownMetric {
                        golden: golden.id.clone(),
                        metric: metric_id.clone(),
                    }
                    .to_string(),
                })?;
                let score = op
                    .execute(metric_id, &golden.expected, candidate)
                    .map_err(|e| EvalDriverError {
                        reason: e.to_string(),
                    })?;
                out.entry(metric_id.clone())
                    .or_default()
                    .0
                    .insert(golden.id.clone(), score);
            }
        }
        Ok(ScoreMatrix(out))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_core::eval::{Golden, Metric};
    use serde_json::json;

    fn empty_eval_set() -> EvalSet {
        EvalSet {
            schema_version: crucible_core::SCHEMA_VERSION.into(),
            id: "test".into(),
            name: "test".into(),
            description: None,
            metrics: BTreeMap::new(),
            goldens: vec![],
        }
    }

    // ---- ExactMatch ----

    #[test]
    fn exact_match_hit() {
        let exp = json!({ "category": "Hardware" });
        let cand = json!({ "category": "Hardware" });
        let v = exact_match("m", &exp, &cand, "category", false).unwrap();
        assert_eq!(v, 1.0);
    }

    #[test]
    fn exact_match_miss() {
        let exp = json!({ "category": "Hardware" });
        let cand = json!({ "category": "Network" });
        assert_eq!(
            exact_match("m", &exp, &cand, "category", false).unwrap(),
            0.0
        );
    }

    #[test]
    fn exact_match_case_insensitive() {
        let exp = json!({ "category": "Hardware" });
        let cand = json!({ "category": "hardware" });
        assert_eq!(
            exact_match("m", &exp, &cand, "category", true).unwrap(),
            1.0
        );
        assert_eq!(
            exact_match("m", &exp, &cand, "category", false).unwrap(),
            0.0
        );
    }

    #[test]
    fn exact_match_missing_field_typed_error() {
        let exp = json!({ "category": "Hardware" });
        let cand = json!({});
        let err = exact_match("m", &exp, &cand, "category", false).unwrap_err();
        assert!(matches!(
            err,
            EvalOpError::MissingField {
                side: "candidate",
                ..
            }
        ));
    }

    #[test]
    fn exact_match_wrong_type_typed_error() {
        let exp = json!({ "category": 42 });
        let cand = json!({ "category": "Hardware" });
        let err = exact_match("m", &exp, &cand, "category", false).unwrap_err();
        assert!(matches!(
            err,
            EvalOpError::WrongType {
                side: "expected",
                ..
            }
        ));
    }

    // ---- SetMembership ----

    #[test]
    fn set_membership_hit() {
        let exp = json!({ "urgency": ["high", "critical"] });
        let cand = json!({ "urgency": "high" });
        assert_eq!(set_membership("m", &exp, &cand, "urgency").unwrap(), 1.0);
    }

    #[test]
    fn set_membership_miss() {
        let exp = json!({ "urgency": ["high", "critical"] });
        let cand = json!({ "urgency": "low" });
        assert_eq!(set_membership("m", &exp, &cand, "urgency").unwrap(), 0.0);
    }

    #[test]
    fn set_membership_expected_must_be_array() {
        let exp = json!({ "urgency": "high" });
        let cand = json!({ "urgency": "high" });
        assert!(matches!(
            set_membership("m", &exp, &cand, "urgency").unwrap_err(),
            EvalOpError::WrongType {
                side: "expected",
                ..
            }
        ));
    }

    // ---- Regex ----

    #[test]
    fn regex_match_hit_and_miss() {
        let pat = Regex::new(r"^\w+@\w+\.com$").unwrap();
        let cand = json!({ "email": "alice@corp.com" });
        assert_eq!(regex_match("m", &cand, "email", &pat).unwrap(), 1.0);
        let cand2 = json!({ "email": "not-an-email" });
        assert_eq!(regex_match("m", &cand2, "email", &pat).unwrap(), 0.0);
    }

    #[test]
    fn regex_bind_rejects_bad_pattern() {
        let m = Metric::Regex {
            on: "x".into(),
            pattern: "[".into(),
        };
        assert!(matches!(
            BoundOp::bind("m", &m).unwrap_err(),
            EvalOpError::BadRegex { .. }
        ));
    }

    // ---- ToolCallMatch ----

    #[test]
    fn tool_call_match_name_only() {
        let exp = json!([{"name": "search"}, {"name": "fetch"}]);
        let cand = json!([
            {"name": "search", "args": {"q": "x"}},
            {"name": "fetch",  "args": {"url": "y"}}
        ]);
        assert_eq!(tool_call_match("m", &exp, &cand, false).unwrap(), 1.0);
    }

    #[test]
    fn tool_call_match_args_required() {
        let exp = json!([{"name": "search", "args": {"q": "x"}}]);
        let cand_match = json!([{"name": "search", "args": {"q": "x"}}]);
        let cand_diff = json!([{"name": "search", "args": {"q": "y"}}]);
        assert_eq!(tool_call_match("m", &exp, &cand_match, true).unwrap(), 1.0);
        assert_eq!(tool_call_match("m", &exp, &cand_diff, true).unwrap(), 0.0);
    }

    #[test]
    fn tool_call_match_length_mismatch_is_zero() {
        let exp = json!([{"name": "search"}, {"name": "fetch"}]);
        let cand = json!([{"name": "search"}]);
        assert_eq!(tool_call_match("m", &exp, &cand, false).unwrap(), 0.0);
    }

    // ---- BoundOp::bind: Unimplemented variants ----

    #[test]
    fn unimplemented_variants_bind_to_unimplemented() {
        // ROUGE + BLEU shipped — only the model-backed variants
        // remain unimplemented today.
        let cases = [
            (
                "embeddingSimilarity",
                Metric::EmbeddingSimilarity {
                    on: "x".into(),
                    threshold: 0.8,
                },
            ),
            (
                "llmJudge",
                Metric::LlmJudge {
                    rubric: "x".into(),
                    scale: None,
                    threshold: None,
                },
            ),
            ("bertScore", Metric::BertScore { threshold: 0.5 }),
        ];
        for (label, m) in cases {
            let bound = BoundOp::bind("m", &m).unwrap();
            let err = bound.execute("m", &json!({}), &json!({})).unwrap_err();
            match err {
                EvalOpError::Unimplemented { kind } => assert_eq!(kind, label),
                other => panic!("expected Unimplemented, got {other:?}"),
            }
        }
    }

    // ---- ROUGE ----

    #[test]
    fn rouge_n_identical_is_one() {
        let toks = tokenize("the quick brown fox jumps over the lazy dog");
        assert!((rouge_n_f1(&toks, &toks, 1) - 1.0).abs() < 1e-9);
        assert!((rouge_n_f1(&toks, &toks, 2) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rouge_n_zero_overlap_is_zero() {
        let cand = tokenize("apples bananas cherries");
        let refr = tokenize("dogs elephants foxes");
        assert_eq!(rouge_n_f1(&cand, &refr, 1), 0.0);
    }

    #[test]
    fn rouge_1_partial_overlap_known_value() {
        // candidate: "the cat sat" → unigrams {the, cat, sat}
        // reference: "the dog sat" → unigrams {the, dog, sat}
        // overlap = 2 (the, sat). |cand|=|ref|=3.
        // P = R = 2/3. F1 = 2 * (2/3 * 2/3) / (2/3 + 2/3) = 2/3.
        let cand = tokenize("the cat sat");
        let refr = tokenize("the dog sat");
        let f1 = rouge_n_f1(&cand, &refr, 1);
        assert!((f1 - 2.0 / 3.0).abs() < 1e-9, "got {f1}");
    }

    #[test]
    fn rouge_1_clipped_overlap() {
        // Candidate repeats "the" three times but reference only has it
        // once — clipped overlap caps at 1 for that token.
        let cand = tokenize("the the the cat");
        let refr = tokenize("the dog cat");
        // unigram overlap: the=min(3,1)=1, cat=min(1,1)=1 → 2
        // P = 2/4 = 0.5; R = 2/3; F1 = 2*0.5*0.6667/(0.5+0.6667) = 4/7
        let f1 = rouge_n_f1(&cand, &refr, 1);
        assert!((f1 - 4.0 / 7.0).abs() < 1e-9, "got {f1}");
    }

    #[test]
    fn rouge_l_identical_is_one() {
        let toks = tokenize("a b c d");
        assert!((rouge_l_f1(&toks, &toks) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rouge_l_simple_lcs() {
        // candidate: "the cat ran" → 3 tokens
        // reference: "the lazy cat ran fast" → 5 tokens
        // LCS = "the cat ran" = 3
        // P = 3/3 = 1.0; R = 3/5 = 0.6; F1 = 2*1*0.6/(1+0.6) = 0.75
        let cand = tokenize("the cat ran");
        let refr = tokenize("the lazy cat ran fast");
        let f1 = rouge_l_f1(&cand, &refr);
        assert!((f1 - 0.75).abs() < 1e-9, "got {f1}");
    }

    #[test]
    fn lcs_correctness() {
        let a: Vec<String> = "a b c d e f".split(' ').map(String::from).collect();
        let b: Vec<String> = "a x c y e z".split(' ').map(String::from).collect();
        // LCS = a, c, e → 3
        assert_eq!(lcs_len(&a, &b), 3);
    }

    #[test]
    fn rouge_via_bound_op_pulls_from_field() {
        let m = Metric::Rouge {
            variant: "rouge-1".into(),
            on: Some("text".into()),
            threshold: 0.5,
        };
        let bound = BoundOp::bind("m", &m).unwrap();
        let exp = json!({"text": "the cat sat"});
        let cand = json!({"text": "the cat sat"});
        let v = bound.execute("m", &exp, &cand).unwrap();
        assert!((v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rouge_via_bound_op_root_string() {
        let m = Metric::Rouge {
            variant: "rouge-l".into(),
            on: None,
            threshold: 0.5,
        };
        let bound = BoundOp::bind("m", &m).unwrap();
        let v = bound
            .execute("m", &json!("the cat ran"), &json!("the cat ran"))
            .unwrap();
        assert!((v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rouge_bind_rejects_unknown_variant() {
        let m = Metric::Rouge {
            variant: "rouge-z".into(),
            on: None,
            threshold: 0.5,
        };
        assert!(matches!(
            BoundOp::bind("m", &m).unwrap_err(),
            EvalOpError::BadRougeVariant { .. }
        ));
    }

    // ---- BLEU ----

    #[test]
    fn bleu_identical_sentences_is_one() {
        // Long enough to populate all four n-gram orders.
        let s = "the quick brown fox jumps over the lazy dog quickly";
        let toks = tokenize(s);
        let v = bleu_4(&toks, &toks);
        assert!((v - 1.0).abs() < 1e-9, "expected 1.0, got {v}");
    }

    #[test]
    fn bleu_disjoint_collapses_to_zero() {
        let cand = tokenize("alpha beta gamma delta");
        let refr = tokenize("uno dos tres cuatro");
        let v = bleu_4(&cand, &refr);
        // Canonical (no-smoothing) BLEU: any zero-overlap order
        // collapses to 0.0. Loud signal to the operator that the
        // candidate has no overlap.
        assert_eq!(v, 0.0);
    }

    #[test]
    fn bleu_partial_overlap_no_4gram_returns_zero() {
        // Cand and ref share unigrams + bigrams but not enough for a
        // 4-gram. Canonical BLEU collapses.
        let cand = tokenize("the cat sat on the mat");
        let refr = tokenize("the cat ran across the lawn");
        let v = bleu_4(&cand, &refr);
        assert_eq!(v, 0.0, "no 4-gram match → canonical BLEU = 0; got {v}");
    }

    #[test]
    fn bleu_brevity_penalty_punishes_short_candidate() {
        // Candidate is a 1-token prefix of the reference. Even though
        // unigram precision is 1.0, BP should drag the score below 1.
        let cand = tokenize("the");
        let refr = tokenize("the quick brown fox jumps");
        let v = bleu_4(&cand, &refr);
        assert!(v < 0.5, "BP should pull score well below 1.0, got {v}");
    }

    #[test]
    fn bleu_via_bound_op_root_string() {
        let m = Metric::Bleu {
            on: None,
            threshold: 0.5,
        };
        let bound = BoundOp::bind("m", &m).unwrap();
        let s = "the quick brown fox jumps over the lazy dog quickly";
        let v = bound.execute("m", &json!(s), &json!(s)).unwrap();
        assert!((v - 1.0).abs() < 1e-9);
    }

    // ---- LocalEvalDriver ----

    fn driver_with(
        metrics: Vec<(&str, Metric)>,
        goldens: Vec<Golden>,
        outputs: Vec<(&str, Value)>,
    ) -> LocalEvalDriver {
        let mut es = empty_eval_set();
        for (k, v) in metrics {
            es.metrics.insert(k.into(), v);
        }
        es.goldens = goldens;
        let outs: BTreeMap<String, Value> = outputs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        LocalEvalDriver::new(es, outs).unwrap()
    }

    fn golden(id: &str, expected: Value, metrics: Vec<&str>) -> Golden {
        Golden {
            id: id.into(),
            input: json!(""),
            expected,
            metrics: metrics.into_iter().map(String::from).collect(),
            metadata: None,
        }
    }

    #[tokio::test]
    async fn driver_scores_two_metrics_two_goldens() {
        let mut d = driver_with(
            vec![
                (
                    "cat",
                    Metric::ExactMatch {
                        on: "category".into(),
                        case_insensitive: None,
                    },
                ),
                (
                    "urg",
                    Metric::SetMembership {
                        on: "urgency".into(),
                    },
                ),
            ],
            vec![
                golden(
                    "g1",
                    json!({"category": "Hardware", "urgency": ["high"]}),
                    vec!["cat", "urg"],
                ),
                golden(
                    "g2",
                    json!({"category": "Network", "urgency": ["medium", "low"]}),
                    vec!["cat", "urg"],
                ),
            ],
            vec![
                ("g1", json!({"category": "Hardware", "urgency": "high"})),
                ("g2", json!({"category": "Network", "urgency": "low"})),
            ],
        );
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "d".into(),
            total_steps: 1,
        };
        let scores = d.score(&model).await.unwrap();
        assert_eq!(scores.0["cat"].0["g1"], 1.0);
        assert_eq!(scores.0["cat"].0["g2"], 1.0);
        assert_eq!(scores.0["urg"].0["g1"], 1.0);
        assert_eq!(scores.0["urg"].0["g2"], 1.0);
    }

    #[tokio::test]
    async fn driver_propagates_unimplemented_as_fail_closed() {
        let mut d = driver_with(
            vec![(
                "judge",
                Metric::LlmJudge {
                    rubric: "x".into(),
                    scale: None,
                    threshold: None,
                },
            )],
            vec![golden("g1", json!({}), vec!["judge"])],
            vec![("g1", json!({}))],
        );
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "d".into(),
            total_steps: 1,
        };
        let err = d.score(&model).await.unwrap_err();
        assert!(err.reason.contains("not implemented"));
    }

    #[tokio::test]
    async fn driver_no_candidate_for_referenced_golden_is_typed_error() {
        let mut d = driver_with(
            vec![(
                "cat",
                Metric::ExactMatch {
                    on: "category".into(),
                    case_insensitive: None,
                },
            )],
            vec![golden("g1", json!({"category": "Hardware"}), vec!["cat"])],
            vec![], // no outputs supplied
        );
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "d".into(),
            total_steps: 1,
        };
        let err = d.score(&model).await.unwrap_err();
        assert!(err.reason.contains("no candidate output"));
    }

    #[tokio::test]
    async fn driver_empty_metrics_means_score_all() {
        // Golden with empty .metrics → score against every metric in
        // the set (the `eval` module documents this behaviour).
        let mut d = driver_with(
            vec![
                (
                    "cat",
                    Metric::ExactMatch {
                        on: "category".into(),
                        case_insensitive: None,
                    },
                ),
                (
                    "urg",
                    Metric::SetMembership {
                        on: "urgency".into(),
                    },
                ),
            ],
            vec![golden(
                "g1",
                json!({"category": "Hardware", "urgency": ["high"]}),
                vec![], // empty → score all
            )],
            vec![("g1", json!({"category": "Hardware", "urgency": "high"}))],
        );
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "d".into(),
            total_steps: 1,
        };
        let scores = d.score(&model).await.unwrap();
        assert_eq!(scores.0.len(), 2);
        assert_eq!(scores.0["cat"].0["g1"], 1.0);
        assert_eq!(scores.0["urg"].0["g1"], 1.0);
    }
}
