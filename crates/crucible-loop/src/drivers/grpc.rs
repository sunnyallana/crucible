//! gRPC training driver — wraps
//! [`crucible_worker_client::TrainerClient`] and drives the
//! `crucible.trainer.v1` contract.
//!
//! # What this owns
//!
//! Connecting to a worker, building a `TrainingRequest`, draining the
//! streaming `TrainingProgress` to a terminal `Completion` (which
//! becomes a [`TrainedModel`]) or `Failure` (which becomes a
//! [`TrainingDriverError`]). Init / Step / Checkpoint events are
//! observed via `tracing::info!` for operator visibility but don't
//! affect the return value.
//!
//! # What this doesn't own
//!
//! * **Retry / backoff** — the orchestrator owns retry policy. The
//!   driver fails closed; a torn stream is a `TrainingDriverError`,
//!   not a silent retry.
//! * **Per-event deadlines** — gRPC streams in real ML training are
//!   long-running (hours). A reasonable deadline is "no event in N
//!   minutes," but tonic doesn't express that natively. Callers
//!   that need it wrap the whole loop in `tokio::time::timeout`.
//!   Connect timeout is bounded.
//! * **Authentication** — the boundary today is local UDS or
//!   in-cluster TCP behind an mTLS gateway, neither of which the
//!   driver authenticates against. mTLS lands with the production-
//!   hardening slice.

use std::time::Duration;

use async_trait::async_trait;
use crucible_worker_client::proto::training_progress::Phase;
use crucible_worker_client::{
    AdapterConfig, ClientError, TrainerClient, TrainingProgress, TrainingRequest,
};
use tokio_stream::StreamExt;

use crate::{TrainedModel, TrainingDriver, TrainingDriverError};

/// Concrete training-request shape for the gRPC driver. Built once
/// at driver construction; the driver clones it per `train()` call
/// and stamps in the run id.
#[derive(Debug, Clone)]
pub struct GrpcTrainerRequest {
    /// Base model id (e.g. `"meta-llama/Llama-3.1-8B-Instruct"`).
    pub base_model: String,
    /// Adapter family + hyperparameters. Maps to the proto's
    /// `AdapterConfig`.
    pub adapter: GrpcAdapterConfig,
    /// Opaque dataset reference.
    pub dataset_ref: String,
    /// Training epochs.
    pub epochs: u32,
    /// Per-step batch size.
    pub batch_size: u32,
    /// Determinism seed material — same string passed to two runs
    /// must produce byte-identical weights.
    pub seed_material: String,
}

/// Adapter spec mirroring the proto's `AdapterConfig`. Lives in the
/// driver crate so callers don't have to touch generated proto
/// types directly.
#[derive(Debug, Clone)]
pub struct GrpcAdapterConfig {
    /// `"lora" | "qlora" | "full"`.
    pub kind: String,
    /// LoRA / QLoRA rank.
    pub r: u32,
    /// LoRA / QLoRA alpha.
    pub alpha: u32,
}

/// gRPC training driver. Cheap to construct (just records the
/// endpoint + request template); connection happens at the start of
/// each `train()` call.
#[derive(Debug, Clone)]
pub struct GrpcTrainer {
    /// Worker endpoint. Bare `host:port` is auto-prefixed with
    /// `http://`.
    endpoint: String,
    /// Connect timeout. Defaults to 5 s — short enough to fail fast
    /// when the worker is down, long enough to absorb a slow
    /// container start. Whole-stream timeout lives in the caller.
    connect_timeout: Duration,
    /// Request template.
    request: GrpcTrainerRequest,
}

impl GrpcTrainer {
    /// Construct a driver that will dial `endpoint` per `train()`
    /// call. `endpoint` accepts either `host:port` (auto-prefixed)
    /// or a full `http://host:port` / `unix://…` URI.
    pub fn new(endpoint: impl Into<String>, request: GrpcTrainerRequest) -> Self {
        Self::with_connect_timeout(endpoint, request, Duration::from_secs(5))
    }

    /// Same as [`new`](Self::new) but with an explicit connect
    /// timeout.
    pub fn with_connect_timeout(
        endpoint: impl Into<String>,
        request: GrpcTrainerRequest,
        connect_timeout: Duration,
    ) -> Self {
        let endpoint = endpoint.into();
        let endpoint = if endpoint.starts_with("http://")
            || endpoint.starts_with("https://")
            || endpoint.starts_with("unix://")
        {
            endpoint
        } else {
            format!("http://{endpoint}")
        };
        Self {
            endpoint,
            connect_timeout,
            request,
        }
    }
}

#[async_trait]
impl TrainingDriver for GrpcTrainer {
    #[tracing::instrument(skip_all, fields(run_id = %run_id, endpoint = %self.endpoint))]
    async fn train(&mut self, run_id: &str) -> Result<TrainedModel, TrainingDriverError> {
        // Connect with a bounded timeout — slow workers shouldn't
        // wedge the orchestrator forever.
        let mut client = match tokio::time::timeout(
            self.connect_timeout,
            TrainerClient::connect(self.endpoint.clone()),
        )
        .await
        {
            Ok(Ok(c)) => c,
            Ok(Err(err)) => return Err(connect_failed(err)),
            Err(_) => {
                return Err(TrainingDriverError {
                    reason: format!(
                        "connect to {} timed out after {}s",
                        self.endpoint,
                        self.connect_timeout.as_secs()
                    ),
                    recoverable: true,
                });
            }
        };

        let req = TrainingRequest {
            run_id: run_id.to_string(),
            base_model: self.request.base_model.clone(),
            adapter: Some(AdapterConfig {
                kind: self.request.adapter.kind.clone(),
                r: self.request.adapter.r,
                alpha: self.request.adapter.alpha,
            }),
            dataset_ref: self.request.dataset_ref.clone(),
            epochs: self.request.epochs,
            batch_size: self.request.batch_size,
            seed_material: self.request.seed_material.clone(),
        };
        tracing::info!(
            base_model = %req.base_model,
            adapter = %req.adapter.as_ref().map(|a| a.kind.as_str()).unwrap_or("?"),
            dataset = %req.dataset_ref,
            "dispatching training request"
        );

        let mut stream = client.start_training(req).await.map_err(rpc_failed)?;

        let mut steps_seen: u64 = 0;
        let mut checkpoints_seen: u64 = 0;

        while let Some(item) = stream.next().await {
            let progress: TrainingProgress = item.map_err(stream_failed)?;
            match progress.phase {
                Some(Phase::Init(init)) => {
                    tracing::info!(
                        base_model_resolved = %init.base_model_resolved,
                        total_steps = init.total_steps,
                        "training init"
                    );
                }
                Some(Phase::Step(step)) => {
                    steps_seen += 1;
                    // Step events are noisy in real training (one per
                    // step). Log at debug to keep info-level orchestrator
                    // logs readable. The aggregate count surfaces at
                    // completion below.
                    tracing::debug!(
                        step = step.step,
                        loss = step.loss,
                        grad_norm = step.grad_norm,
                        tokens_per_second = step.tokens_per_second,
                        "training step"
                    );
                }
                Some(Phase::Checkpoint(cp)) => {
                    checkpoints_seen += 1;
                    tracing::info!(
                        step = cp.step,
                        uri = %cp.checkpoint_uri,
                        "checkpoint written"
                    );
                }
                Some(Phase::Completion(c)) => {
                    tracing::info!(
                        steps = steps_seen,
                        checkpoints = checkpoints_seen,
                        digest = %c.digest,
                        uri = %c.model_uri,
                        "training completed"
                    );
                    return Ok(TrainedModel {
                        model_uri: c.model_uri,
                        digest: c.digest,
                        total_steps: c.total_steps,
                    });
                }
                Some(Phase::Failure(f)) => {
                    let recoverable = matches!(f.recoverable.as_str(), "true");
                    tracing::error!(
                        reason = %f.reason,
                        recoverable = recoverable,
                        "training failed"
                    );
                    return Err(TrainingDriverError {
                        reason: f.reason,
                        recoverable,
                    });
                }
                None => {
                    // Server bug: emitted a TrainingProgress with no
                    // phase. Don't speculate, fail closed.
                    return Err(TrainingDriverError {
                        reason: "trainer emitted a TrainingProgress event with no phase set".into(),
                        recoverable: false,
                    });
                }
            }
        }

        // Stream closed without a terminal Completion or Failure.
        // That's a server bug — the contract requires one of those
        // before the stream ends.
        Err(TrainingDriverError {
            reason: format!(
                "training stream ended without Completion or Failure (steps seen: {steps_seen}, checkpoints: {checkpoints_seen})"
            ),
            recoverable: false,
        })
    }
}

fn connect_failed(err: ClientError) -> TrainingDriverError {
    TrainingDriverError {
        reason: format!("connect: {err}"),
        recoverable: true,
    }
}

fn rpc_failed(err: ClientError) -> TrainingDriverError {
    TrainingDriverError {
        reason: format!("StartTraining rpc: {err}"),
        recoverable: false,
    }
}

fn stream_failed(err: tonic::Status) -> TrainingDriverError {
    TrainingDriverError {
        reason: format!("training stream: {err}"),
        // Per gRPC convention, UNAVAILABLE / DEADLINE_EXCEEDED are
        // worth retrying; INVALID_ARGUMENT / FAILED_PRECONDITION
        // are not. Honor that distinction for the orchestrator.
        recoverable: matches!(
            err.code(),
            tonic::Code::Unavailable | tonic::Code::DeadlineExceeded | tonic::Code::Aborted
        ),
    }
}

// ---------------------------------------------------------------------------
// Tests — in-process tonic mock server
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_worker_client::proto::trainer_server::{Trainer, TrainerServer};
    use crucible_worker_client::proto::training_progress::Phase;
    use crucible_worker_client::{
        Checkpoint, Completion, Failure, HealthCheckRequest, HealthCheckResponse, InitPhase,
        StepMetrics,
    };
    use std::net::SocketAddr;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::transport::Server;
    use tonic::{Request, Response, Status};

    /// Per-test scripted backend. Each test instantiates with a list
    /// of phases the server emits in order.
    struct Scripted {
        events: Vec<Phase>,
    }

    #[tonic::async_trait]
    impl Trainer for Scripted {
        async fn health_check(
            &self,
            _req: Request<HealthCheckRequest>,
        ) -> Result<Response<HealthCheckResponse>, Status> {
            Ok(Response::new(HealthCheckResponse {
                version: "test".into(),
                capabilities: vec!["cpu-dry-run".into()],
            }))
        }

        type StartTrainingStream = ReceiverStream<Result<TrainingProgress, Status>>;

        async fn start_training(
            &self,
            req: Request<TrainingRequest>,
        ) -> Result<Response<Self::StartTrainingStream>, Status> {
            let run_id = req.into_inner().run_id;
            let events = self.events.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                for phase in events {
                    let _ = tx
                        .send(Ok(TrainingProgress {
                            run_id: run_id.clone(),
                            phase: Some(phase),
                        }))
                        .await;
                }
            });
            Ok(Response::new(ReceiverStream::new(rx)))
        }
    }

    async fn spin_server(events: Vec<Phase>) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stream = tokio_stream::wrappers::TcpListenerStream::new(listener);
        tokio::spawn(async move {
            Server::builder()
                .add_service(TrainerServer::new(Scripted { events }))
                .serve_with_incoming(stream)
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        addr
    }

    fn req() -> GrpcTrainerRequest {
        GrpcTrainerRequest {
            base_model: "test-base".into(),
            adapter: GrpcAdapterConfig {
                kind: "lora".into(),
                r: 8,
                alpha: 16,
            },
            dataset_ref: "test.dataset".into(),
            epochs: 1,
            batch_size: 2,
            seed_material: "seed".into(),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn happy_path_returns_trained_model() {
        let addr = spin_server(vec![
            Phase::Init(InitPhase {
                base_model_resolved: "test-base@123".into(),
                total_steps: 3,
            }),
            Phase::Step(StepMetrics {
                step: 1,
                loss: 1.0,
                grad_norm: 0.5,
                tokens_per_second: 1000,
            }),
            Phase::Step(StepMetrics {
                step: 2,
                loss: 0.7,
                grad_norm: 0.4,
                tokens_per_second: 1000,
            }),
            Phase::Step(StepMetrics {
                step: 3,
                loss: 0.5,
                grad_norm: 0.3,
                tokens_per_second: 1000,
            }),
            Phase::Checkpoint(Checkpoint {
                step: 3,
                checkpoint_uri: "memory://test/ckpt".into(),
            }),
            Phase::Completion(Completion {
                model_uri: "memory://test/final".into(),
                digest: "sha256:beef".into(),
                total_steps: 3,
            }),
        ])
        .await;
        let mut t = GrpcTrainer::new(format!("{addr}"), req());
        let m = t.train("run-x").await.expect("happy path");
        assert_eq!(m.model_uri, "memory://test/final");
        assert_eq!(m.digest, "sha256:beef");
        assert_eq!(m.total_steps, 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failure_event_maps_to_typed_error() {
        let addr = spin_server(vec![
            Phase::Init(InitPhase {
                base_model_resolved: "x".into(),
                total_steps: 1,
            }),
            Phase::Failure(Failure {
                reason: "CUDA OOM at step 142".into(),
                recoverable: "false".into(),
            }),
        ])
        .await;
        let mut t = GrpcTrainer::new(format!("{addr}"), req());
        let err = t.train("run-fail").await.unwrap_err();
        assert!(err.reason.contains("CUDA OOM"));
        assert!(!err.recoverable);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failure_marked_recoverable_round_trips() {
        let addr = spin_server(vec![Phase::Failure(Failure {
            reason: "preempted".into(),
            recoverable: "true".into(),
        })])
        .await;
        let mut t = GrpcTrainer::new(format!("{addr}"), req());
        let err = t.train("run-pmpt").await.unwrap_err();
        assert!(err.recoverable, "recoverable=true must round-trip");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_ending_without_terminal_event_fails_closed() {
        // Server emits Init + a step then closes without
        // Completion/Failure — server-side bug. Driver fails closed
        // rather than silently treating that as a 0-step success.
        let addr = spin_server(vec![
            Phase::Init(InitPhase {
                base_model_resolved: "x".into(),
                total_steps: 5,
            }),
            Phase::Step(StepMetrics {
                step: 1,
                loss: 1.0,
                grad_norm: 0.3,
                tokens_per_second: 800,
            }),
        ])
        .await;
        let mut t = GrpcTrainer::new(format!("{addr}"), req());
        let err = t.train("run-truncated").await.unwrap_err();
        assert!(
            err.reason.contains("without Completion or Failure"),
            "expected truncation error, got: {}",
            err.reason
        );
        assert!(!err.recoverable, "truncated streams aren't auto-retryable");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn connect_to_dead_endpoint_fails_recoverable() {
        // No server listening on this port. Connect timeout is short
        // so the test runs fast.
        let mut t =
            GrpcTrainer::with_connect_timeout("127.0.0.1:1", req(), Duration::from_millis(250));
        let err = t.train("run-dead").await.unwrap_err();
        assert!(err.recoverable, "connect failures are retryable by policy");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn endpoint_without_scheme_is_auto_prefixed() {
        // GrpcTrainer accepts bare host:port and auto-adds http://.
        let addr = spin_server(vec![Phase::Completion(Completion {
            model_uri: "memory://x".into(),
            digest: "sha256:dead".into(),
            total_steps: 0,
        })])
        .await;
        let bare = format!("{}", addr);
        assert!(!bare.starts_with("http"));
        let mut t = GrpcTrainer::new(bare, req());
        let m = t.train("run-bare").await.expect("should connect");
        assert_eq!(m.digest, "sha256:dead");
    }
}
