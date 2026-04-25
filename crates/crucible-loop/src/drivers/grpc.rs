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
//! * **Authentication** — the boundary today is local UDS or
//!   in-cluster TCP behind an mTLS gateway, neither of which the
//!   driver authenticates against. mTLS lands with the production-
//!   hardening slice.
//!
//! # Deadlines
//!
//! Three independent knobs:
//!
//! * `connect_timeout` — bound on dialing the worker. Defaults to 5 s.
//!   Failure is mapped to a recoverable `TrainingDriverError`.
//! * `request_deadline` — bound on the **initial** `StartTraining`
//!   RPC (server returning a streaming response). Propagated to the
//!   server via tonic's `grpc-timeout` header so the server can
//!   cancel its own work on expiry. Optional — `None` means unbounded.
//! * `event_deadline` — bound on the gap between two consecutive
//!   stream events. ML training is long-running (hours), so a
//!   whole-call deadline is wrong; "no progress for N minutes" is the
//!   useful signal. Optional — `None` means unbounded. Implemented
//!   client-side via `tokio::time::timeout` around `stream.next()`.
//!
//! Timeouts of either deadline map to `recoverable: true` — a stalled
//! worker often unsticks; the orchestrator owns whether to actually
//! retry.

use std::time::Duration;

use async_trait::async_trait;
use crucible_worker_client::proto::training_progress::Phase;
use crucible_worker_client::{
    AdapterConfig, ClientError, TlsConfig, TrainerClient, TrainingProgress, TrainingRequest,
};
use tokio_stream::StreamExt;

use crate::{TrainedModel, TrainingDriver, TrainingDriverError};

/// Re-export for callers wiring TLS into a [`GrpcTrainer`].
pub use crucible_worker_client::TlsConfig as GrpcTlsConfig;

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
    /// `http://` (or `https://` when `tls` is set).
    endpoint: String,
    /// Connect timeout. Defaults to 5 s — short enough to fail fast
    /// when the worker is down, long enough to absorb a slow
    /// container start.
    connect_timeout: Duration,
    /// Initial-RPC deadline. `None` = unbounded. Bounds how long the
    /// client waits for the server to begin streaming — propagated to
    /// the server via tonic's `grpc-timeout` header.
    request_deadline: Option<Duration>,
    /// Per-event deadline. `None` = unbounded. Bounds the gap between
    /// two consecutive events on the progress stream — fires on a
    /// stalled server even mid-stream.
    event_deadline: Option<Duration>,
    /// Optional mTLS material. When set, the driver dials over
    /// HTTPS and presents the supplied client cert.
    tls: Option<TlsConfig>,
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
    /// timeout. Request and event deadlines remain unbounded — use
    /// [`Self::with_deadlines`] when those need to be set too.
    pub fn with_connect_timeout(
        endpoint: impl Into<String>,
        request: GrpcTrainerRequest,
        connect_timeout: Duration,
    ) -> Self {
        let endpoint = normalize_endpoint(endpoint.into(), false);
        Self {
            endpoint,
            connect_timeout,
            request_deadline: None,
            event_deadline: None,
            tls: None,
            request,
        }
    }

    /// Construct with all three deadlines set. `request_deadline` /
    /// `event_deadline` `None` means unbounded for that knob — the
    /// connect timeout is always bounded since it has a meaningful
    /// default (5 s).
    pub fn with_deadlines(
        endpoint: impl Into<String>,
        request: GrpcTrainerRequest,
        connect_timeout: Duration,
        request_deadline: Option<Duration>,
        event_deadline: Option<Duration>,
    ) -> Self {
        Self {
            endpoint: normalize_endpoint(endpoint.into(), false),
            connect_timeout,
            request_deadline,
            event_deadline,
            tls: None,
            request,
        }
    }

    /// Attach an mTLS config. When set, the driver dials the worker
    /// over HTTPS and presents the supplied client cert. Combine
    /// with [`Self::with_deadlines`] / [`Self::with_connect_timeout`]
    /// via the chainable builder pattern below.
    pub fn with_tls(mut self, tls: TlsConfig) -> Self {
        // Switch the endpoint scheme to https now that we know TLS
        // is in use — saves YAML authors from caring about scheme.
        self.endpoint = upgrade_scheme_to_https(&self.endpoint);
        self.tls = Some(tls);
        self
    }
}

fn normalize_endpoint(endpoint: String, tls: bool) -> String {
    if endpoint.starts_with("http://")
        || endpoint.starts_with("https://")
        || endpoint.starts_with("unix://")
    {
        endpoint
    } else if tls {
        format!("https://{endpoint}")
    } else {
        format!("http://{endpoint}")
    }
}

fn upgrade_scheme_to_https(endpoint: &str) -> String {
    if let Some(rest) = endpoint.strip_prefix("http://") {
        format!("https://{rest}")
    } else {
        endpoint.to_string()
    }
}

#[async_trait]
impl TrainingDriver for GrpcTrainer {
    #[tracing::instrument(skip_all, fields(run_id = %run_id, endpoint = %self.endpoint))]
    async fn train(&mut self, run_id: &str) -> Result<TrainedModel, TrainingDriverError> {
        // Connect with a bounded timeout — slow workers shouldn't
        // wedge the orchestrator forever. mTLS path goes through
        // `connect_with_tls`; plain path uses `connect`.
        let connect_fut = async {
            match &self.tls {
                Some(tls) => TrainerClient::connect_with_tls(self.endpoint.clone(), tls).await,
                None => TrainerClient::connect(self.endpoint.clone()).await,
            }
        };
        let mut client = match tokio::time::timeout(self.connect_timeout, connect_fut).await {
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

        let mut stream = match self.request_deadline {
            Some(d) => client
                .start_training_with_timeout(req, d)
                .await
                .map_err(rpc_failed)?,
            None => client.start_training(req).await.map_err(rpc_failed)?,
        };

        let mut steps_seen: u64 = 0;
        let mut checkpoints_seen: u64 = 0;

        loop {
            let next = match self.event_deadline {
                Some(d) => match tokio::time::timeout(d, stream.next()).await {
                    Ok(item) => item,
                    Err(_) => {
                        // Per-event stall — server is alive (the stream
                        // hasn't errored) but isn't producing progress.
                        // Retryable by policy; the orchestrator decides
                        // whether to actually retry.
                        return Err(TrainingDriverError {
                            reason: format!(
                                "no training progress event in {}s (steps seen: {steps_seen}, checkpoints: {checkpoints_seen})",
                                d.as_secs()
                            ),
                            recoverable: true,
                        });
                    }
                },
                None => stream.next().await,
            };
            let item = match next {
                Some(item) => item,
                None => break,
            };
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

    /// Backend that delays each scripted phase by `inter_event_delay`
    /// before sending it. Used to test the per-event deadline knob —
    /// the connection stays alive but the stream stalls.
    struct StallingBackend {
        events: Vec<Phase>,
        inter_event_delay: Duration,
    }

    #[tonic::async_trait]
    impl Trainer for StallingBackend {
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
            let delay = self.inter_event_delay;
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                for phase in events {
                    tokio::time::sleep(delay).await;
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

    async fn spin_stalling_server(events: Vec<Phase>, delay: Duration) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stream = tokio_stream::wrappers::TcpListenerStream::new(listener);
        tokio::spawn(async move {
            Server::builder()
                .add_service(TrainerServer::new(StallingBackend {
                    events,
                    inter_event_delay: delay,
                }))
                .serve_with_incoming(stream)
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn event_deadline_fires_on_stalled_stream() {
        // Server emits Init then waits 2s before the first Step. A
        // 250ms event deadline trips on the *next* event after Init,
        // returning a recoverable timeout error rather than letting
        // the loop hang indefinitely on a stalled trainer.
        let addr = spin_stalling_server(
            vec![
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
                Phase::Completion(Completion {
                    model_uri: "memory://x".into(),
                    digest: "sha256:dead".into(),
                    total_steps: 1,
                }),
            ],
            Duration::from_secs(2),
        )
        .await;
        let mut t = GrpcTrainer::with_deadlines(
            format!("{addr}"),
            req(),
            Duration::from_secs(5),
            None,
            Some(Duration::from_millis(250)),
        );
        let err = t.train("run-stall").await.unwrap_err();
        assert!(
            err.reason.contains("no training progress event"),
            "expected event-deadline timeout, got: {}",
            err.reason
        );
        assert!(
            err.recoverable,
            "stalled stream should be recoverable by policy"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn event_deadline_does_not_fire_on_steady_stream() {
        // Same server but well within the deadline — steady progress
        // doesn't trip even with a deadline configured.
        let addr = spin_stalling_server(
            vec![
                Phase::Init(InitPhase {
                    base_model_resolved: "x".into(),
                    total_steps: 1,
                }),
                Phase::Completion(Completion {
                    model_uri: "memory://x".into(),
                    digest: "sha256:beef".into(),
                    total_steps: 1,
                }),
            ],
            Duration::from_millis(10),
        )
        .await;
        let mut t = GrpcTrainer::with_deadlines(
            format!("{addr}"),
            req(),
            Duration::from_secs(5),
            None,
            Some(Duration::from_secs(2)),
        );
        let m = t.train("run-fast").await.expect("steady stream completes");
        assert_eq!(m.digest, "sha256:beef");
    }

    /// Spin a tonic server with mTLS — clients must present a cert
    /// signed by the test CA, and the server's cert must validate
    /// against the same CA on the client side.
    async fn spin_mtls_server(
        events: Vec<Phase>,
        server_cert_pem: String,
        server_key_pem: String,
        client_ca_pem: String,
    ) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stream = tokio_stream::wrappers::TcpListenerStream::new(listener);
        let identity = tonic::transport::Identity::from_pem(server_cert_pem, server_key_pem);
        let client_ca = tonic::transport::Certificate::from_pem(client_ca_pem);
        let tls_cfg = tonic::transport::ServerTlsConfig::new()
            .identity(identity)
            .client_ca_root(client_ca);
        tokio::spawn(async move {
            Server::builder()
                .tls_config(tls_cfg)
                .unwrap()
                .add_service(TrainerServer::new(Scripted { events }))
                .serve_with_incoming(stream)
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        addr
    }

    /// Mint a fresh CA + server cert + client cert keyed for the
    /// loopback dev flow. Returns
    /// `(ca_pem, server_cert_pem, server_key_pem, client_cert_pem,
    /// client_key_pem)`.
    fn mint_mtls_pki() -> (String, String, String, String, String) {
        use rcgen::{
            BasicConstraints, CertificateParams, DistinguishedName, ExtendedKeyUsagePurpose, IsCa,
            KeyPair, KeyUsagePurpose, SanType,
        };
        let mut ca_p = CertificateParams::new(Vec::new()).unwrap();
        ca_p.distinguished_name = DistinguishedName::new();
        ca_p.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_p.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let ca_kp = KeyPair::generate().unwrap();
        let ca = ca_p.self_signed(&ca_kp).unwrap();

        let mut srv_p = CertificateParams::new(Vec::new()).unwrap();
        srv_p.subject_alt_names = vec![
            SanType::DnsName("localhost".try_into().unwrap()),
            SanType::IpAddress("127.0.0.1".parse().unwrap()),
        ];
        srv_p.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let srv_kp = KeyPair::generate().unwrap();
        let srv = srv_p.signed_by(&srv_kp, &ca, &ca_kp).unwrap();

        let mut cli_p = CertificateParams::new(Vec::new()).unwrap();
        cli_p.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let cli_kp = KeyPair::generate().unwrap();
        let cli = cli_p.signed_by(&cli_kp, &ca, &ca_kp).unwrap();

        (
            ca.pem(),
            srv.pem(),
            srv_kp.serialize_pem(),
            cli.pem(),
            cli_kp.serialize_pem(),
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mtls_happy_path_returns_trained_model() {
        let (ca_pem, srv_cert, srv_key, cli_cert, cli_key) = mint_mtls_pki();
        let addr = spin_mtls_server(
            vec![
                Phase::Init(InitPhase {
                    base_model_resolved: "tls-base".into(),
                    total_steps: 1,
                }),
                Phase::Completion(Completion {
                    model_uri: "memory://tls/final".into(),
                    digest: "sha256:t1s".into(),
                    total_steps: 1,
                }),
            ],
            srv_cert,
            srv_key,
            ca_pem.clone(),
        )
        .await;
        let tls = TlsConfig {
            ca_pem: ca_pem.into_bytes(),
            client_cert_pem: cli_cert.into_bytes(),
            client_key_pem: cli_key.into_bytes(),
            // Dialing via 127.0.0.1; the server cert has 127.0.0.1
            // in its IP SANs, so no override is needed. Setting
            // explicitly to confirm the field round-trips.
            domain_name: Some("localhost".into()),
        };
        let mut t =
            GrpcTrainer::new(format!("https://localhost:{}", addr.port()), req()).with_tls(tls);
        let m = t.train("run-tls").await.expect("mtls path completes");
        assert_eq!(m.digest, "sha256:t1s");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mtls_rejects_client_without_cert() {
        // Same server config (mTLS-required) but the client connects
        // without a TLS config at all — the connect must fail rather
        // than silently downgrading to plaintext.
        let (ca_pem, srv_cert, srv_key, _cli_cert, _cli_key) = mint_mtls_pki();
        let addr = spin_mtls_server(
            vec![Phase::Completion(Completion {
                model_uri: "x".into(),
                digest: "y".into(),
                total_steps: 0,
            })],
            srv_cert,
            srv_key,
            ca_pem,
        )
        .await;
        // No `.with_tls(...)` — plain HTTP dial against an HTTPS port.
        let mut t = GrpcTrainer::with_connect_timeout(
            format!("http://localhost:{}", addr.port()),
            req(),
            Duration::from_millis(500),
        );
        let err = t.train("run-tls-noauth").await.unwrap_err();
        // Either a connect error or a stream-level failure — both are
        // acceptable evidence that the server didn't accept the
        // unauthenticated client.
        assert!(
            err.reason.contains("connect")
                || err.reason.contains("rpc")
                || err.reason.contains("training stream"),
            "expected TLS handshake failure, got: {}",
            err.reason
        );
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
