//! Fixed-response drivers — return a pre-computed value, no I/O.
//!
//! Useful wherever "real" training/eval doesn't fit: CLI demos on a
//! CPU-only box, unit tests that only care about the orchestrator
//! state machine, golden-file regression tests that need
//! byte-reproducibility.
//!
//! Both types hold *owned* values and return clones on each call, so
//! the driver can be re-invoked inside an idempotency retry loop and
//! always produce the same outcome.

use async_trait::async_trait;
use crucible_core::promotion::ScoreMatrix;

use crate::{EvalDriver, EvalDriverError, TrainedModel, TrainingDriver, TrainingDriverError};

/// Training driver that ignores the run id and returns a fixed
/// [`TrainedModel`] (or a fixed error). No compute, no network.
#[derive(Debug, Clone)]
pub struct FixedTrainer {
    response: Result<TrainedModel, TrainingDriverError>,
}

impl FixedTrainer {
    /// Succeed with `model` on every call.
    pub fn ok(model: TrainedModel) -> Self {
        Self {
            response: Ok(model),
        }
    }

    /// Fail with `error` on every call.
    pub fn err(error: TrainingDriverError) -> Self {
        Self {
            response: Err(error),
        }
    }
}

#[async_trait]
impl TrainingDriver for FixedTrainer {
    async fn train(&mut self, _run_id: &str) -> Result<TrainedModel, TrainingDriverError> {
        self.response.clone()
    }
}

/// Eval driver that ignores the trained model and returns a fixed
/// [`ScoreMatrix`] (or a fixed error). Pairs with [`FixedTrainer`]
/// for CPU-only end-to-end demos.
#[derive(Debug, Clone)]
pub struct FixedEvaluator {
    response: Result<ScoreMatrix, EvalDriverError>,
}

impl FixedEvaluator {
    /// Succeed with `scores` on every call.
    pub fn ok(scores: ScoreMatrix) -> Self {
        Self {
            response: Ok(scores),
        }
    }

    /// Fail with `error` on every call.
    pub fn err(error: EvalDriverError) -> Self {
        Self {
            response: Err(error),
        }
    }
}

#[async_trait]
impl EvalDriver for FixedEvaluator {
    async fn score(&mut self, _model: &TrainedModel) -> Result<ScoreMatrix, EvalDriverError> {
        self.response.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fixed_trainer_ok_returns_clone_each_call() {
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "sha256:deadbeef".into(),
            total_steps: 3,
        };
        let mut t = FixedTrainer::ok(model.clone());
        let a = t.train("r").await.unwrap();
        let b = t.train("r").await.unwrap();
        assert_eq!(a, model);
        assert_eq!(b, model);
    }

    #[tokio::test]
    async fn fixed_trainer_err_is_stable() {
        let err = TrainingDriverError {
            reason: "CUDA OOM".into(),
            recoverable: false,
        };
        let mut t = FixedTrainer::err(err.clone());
        assert_eq!(t.train("r").await.unwrap_err(), err);
    }

    #[tokio::test]
    async fn fixed_evaluator_ok_returns_clone_each_call() {
        let model = TrainedModel {
            model_uri: "u".into(),
            digest: "sha256:x".into(),
            total_steps: 1,
        };
        let scores = ScoreMatrix::default();
        let mut e = FixedEvaluator::ok(scores.clone());
        assert_eq!(e.score(&model).await.unwrap(), scores);
        assert_eq!(e.score(&model).await.unwrap(), scores);
    }
}
