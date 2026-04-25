//! Rust gRPC client for the Crucible training worker.
//!
//! Speaks the `crucible.trainer.v1` contract defined in
//! [`proto/crucible-trainer-v1.proto`](../../../proto/crucible-trainer-v1.proto)
//! against the Python worker in
//! [`workers/trainer`](../../../workers/trainer). Boundary is gRPC
//! over localhost TCP in dev / UDS on-prem / network gRPC in K8s; the
//! transport is up to the caller at `connect` time.
//!
//! # Today
//!
//! Thin async wrapper over the tonic-generated stubs: `connect`,
//! `health_check`, and a streaming `start_training`. The tonic types
//! are re-exported from [`proto`] so callers don't need to learn the
//! generated module path.
//!
//! # Scope cuts
//!
//! No retry / reconnect / backoff — the orchestrator (Phase 5) owns
//! that policy; this client is a transport primitive. No UDS helper
//! either; pass a full URI (`http://127.0.0.1:50051`) at
//! `TrainerClient::connect` and let tonic's transport layer route.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::pin::Pin;
use std::time::Duration;

use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity};
use tonic::{Request, Streaming};

/// The tonic-generated types (messages + client + server).
pub mod proto {
    #![allow(missing_docs, clippy::all)]
    tonic::include_proto!("crucible.trainer.v1");
}

pub use proto::trainer_client::TrainerClient as RawTrainerClient;
pub use proto::{
    AdapterConfig, Checkpoint, Completion, Failure, HealthCheckRequest, HealthCheckResponse,
    InitPhase, StepMetrics, TrainingProgress, TrainingRequest,
};

/// Thin async wrapper over the tonic-generated client. Hides the
/// connect-ceremony and returns a stream-friendly `start_training`.
#[derive(Debug, Clone)]
pub struct TrainerClient {
    inner: RawTrainerClient<Channel>,
}

/// Errors surfaced by [`TrainerClient`].
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// Couldn't parse or resolve the supplied endpoint URI.
    #[error("endpoint: {0}")]
    Endpoint(#[from] tonic::transport::Error),

    /// RPC failed (network error, server-side abort, or the server
    /// closed the stream mid-call).
    #[error("rpc: {0}")]
    Rpc(#[from] tonic::Status),
}

/// Boxed-stream alias so callers don't need to write the generic.
pub type ProgressStream =
    Pin<Box<dyn tokio_stream::Stream<Item = Result<TrainingProgress, tonic::Status>> + Send>>;

/// TLS material for connecting to a trainer worker over mTLS.
///
/// Stored as bytes (PEM) rather than paths so the caller controls
/// where they're loaded from — typically from the filesystem in
/// `loop run`, but a future deploy could surface them from a vault
/// or k8s secret without touching this struct.
///
/// `domain_name` is the SAN to validate against the server cert.
/// Defaults to whatever's in the URI when omitted, but mTLS deploys
/// often dial via IP and need an explicit name override.
#[derive(Debug, Clone)]
pub struct TlsConfig {
    /// PEM-encoded CA bundle the client trusts to sign the server's
    /// certificate. Required.
    pub ca_pem: Vec<u8>,
    /// PEM-encoded client certificate the client presents to the
    /// server for mutual auth. Required for mTLS; omit for
    /// server-only TLS (which we don't currently expose at the CLI
    /// surface but the type supports).
    pub client_cert_pem: Vec<u8>,
    /// PEM-encoded private key paired with `client_cert_pem`.
    pub client_key_pem: Vec<u8>,
    /// Optional SAN to validate against the server cert. When
    /// `None`, the host portion of the URI is used.
    pub domain_name: Option<String>,
}

impl TrainerClient {
    /// Connect to a trainer worker at `endpoint`. `endpoint` is any
    /// URI tonic's transport accepts — `http://127.0.0.1:50051` for
    /// local dev, `http://[::1]:50051` for IPv6, etc.
    #[tracing::instrument(level = "debug", skip_all)]
    pub async fn connect(endpoint: impl Into<String>) -> Result<Self, ClientError> {
        let endpoint_str = endpoint.into();
        tracing::debug!(endpoint = %endpoint_str, "dialing trainer");
        let ep = Endpoint::from_shared(endpoint_str)?;
        let channel = ep.connect().await?;
        tracing::debug!("connected to trainer");
        Ok(Self {
            inner: RawTrainerClient::new(channel),
        })
    }

    /// Same as [`Self::connect`] but with mTLS. The endpoint must
    /// use the `https://` scheme; an `http://` URI is rewritten
    /// here so YAML configs can stay scheme-agnostic.
    ///
    /// Tonic uses tokio-rustls under the hood (the `tls` feature),
    /// pure Rust on every platform — no OpenSSL / SChannel
    /// dependency at runtime.
    #[tracing::instrument(level = "debug", skip_all)]
    pub async fn connect_with_tls(
        endpoint: impl Into<String>,
        tls: &TlsConfig,
    ) -> Result<Self, ClientError> {
        let mut endpoint_str = endpoint.into();
        if let Some(rest) = endpoint_str.strip_prefix("http://") {
            endpoint_str = format!("https://{rest}");
        }
        tracing::debug!(endpoint = %endpoint_str, "dialing trainer over mTLS");

        let identity = Identity::from_pem(&tls.client_cert_pem, &tls.client_key_pem);
        let mut tls_config =
            ClientTlsConfig::new().ca_certificate(Certificate::from_pem(&tls.ca_pem));
        tls_config = tls_config.identity(identity);
        if let Some(name) = &tls.domain_name {
            tls_config = tls_config.domain_name(name.clone());
        }

        let ep = Endpoint::from_shared(endpoint_str)?.tls_config(tls_config)?;
        let channel = ep.connect().await?;
        tracing::debug!("connected to trainer (mTLS)");
        Ok(Self {
            inner: RawTrainerClient::new(channel),
        })
    }

    /// Call `HealthCheck` and return the response. Use on connect to
    /// confirm the worker version + capabilities before dispatching
    /// real work.
    ///
    /// No request deadline — use [`Self::health_check_with_timeout`]
    /// when calling against a remote worker where a slow response
    /// indicates a problem rather than the call still arriving.
    #[tracing::instrument(level = "debug", skip_all)]
    pub async fn health_check(&mut self) -> Result<HealthCheckResponse, ClientError> {
        let resp = self.inner.health_check(HealthCheckRequest {}).await?;
        let body = resp.into_inner();
        tracing::debug!(version = %body.version, capabilities = ?body.capabilities, "health ok");
        Ok(body)
    }

    /// Same as [`Self::health_check`] but with a per-request deadline
    /// propagated to the server via tonic's `grpc-timeout` header.
    /// On expiry the server cancels and returns
    /// `Status::deadline_exceeded`, which surfaces here as
    /// `ClientError::Rpc(Status { code: DeadlineExceeded, .. })` —
    /// the orchestrator's standard "recoverable" mapping picks it up.
    #[tracing::instrument(level = "debug", skip_all, fields(timeout_ms = timeout.as_millis() as u64))]
    pub async fn health_check_with_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<HealthCheckResponse, ClientError> {
        let mut req = Request::new(HealthCheckRequest {});
        req.set_timeout(timeout);
        let resp = self.inner.health_check(req).await?;
        let body = resp.into_inner();
        tracing::debug!(version = %body.version, capabilities = ?body.capabilities, "health ok");
        Ok(body)
    }

    /// Call `StartTraining` and return the progress stream.
    ///
    /// Consumer pattern — the stream yields `Result<TrainingProgress>`
    /// until the worker closes it (terminal `completion` or `failure`
    /// event, or transport error).
    ///
    /// No request deadline. Long-running training streams need
    /// per-event deadlines, not a whole-call deadline; the orchestrator
    /// (in [`crucible_loop::drivers::grpc::GrpcTrainer`]) wraps the
    /// initial dispatch in [`Self::start_training_with_timeout`] and
    /// each `stream.next()` in `tokio::time::timeout` with the event
    /// deadline.
    #[tracing::instrument(level = "info", skip_all, fields(run_id = %request.run_id))]
    pub async fn start_training(
        &mut self,
        request: TrainingRequest,
    ) -> Result<Streaming<TrainingProgress>, ClientError> {
        tracing::info!(
            base_model = %request.base_model,
            epochs = request.epochs,
            batch_size = request.batch_size,
            "dispatching training request"
        );
        let resp = self.inner.start_training(request).await?;
        Ok(resp.into_inner())
    }

    /// Same as [`Self::start_training`] but with a deadline on the
    /// **initial** RPC dispatch only — the deadline applies to the
    /// server returning a streaming response, not to the duration of
    /// the stream itself. Per-event deadlines are the caller's
    /// responsibility (wrap each `stream.next()` in
    /// `tokio::time::timeout`).
    #[tracing::instrument(level = "info", skip_all, fields(run_id = %request.run_id, timeout_ms = timeout.as_millis() as u64))]
    pub async fn start_training_with_timeout(
        &mut self,
        request: TrainingRequest,
        timeout: Duration,
    ) -> Result<Streaming<TrainingProgress>, ClientError> {
        tracing::info!(
            base_model = %request.base_model,
            epochs = request.epochs,
            batch_size = request.batch_size,
            "dispatching training request (with request deadline)"
        );
        let mut req = Request::new(request);
        req.set_timeout(timeout);
        let resp = self.inner.start_training(req).await?;
        Ok(resp.into_inner())
    }
}

// ---------------------------------------------------------------------------
// Tests — pure Rust, no Python dep. A tonic-in-Rust mock server
// implements the Trainer service with scripted responses; the client
// connects to it in-process.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use proto::trainer_server::{Trainer, TrainerServer};
    use proto::training_progress::Phase;
    use std::net::SocketAddr;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::transport::Server;
    use tonic::{Request, Response, Status};

    /// Mock backend — mirrors the Python dry-run in `server.py` so
    /// Rust-side tests validate both client + generated types without
    /// spinning Python.
    struct MockTrainer;

    const MOCK_VERSION: &str = "0.1.0-mock";
    const MOCK_CAPS: &[&str] = &["cpu-dry-run"];
    const MOCK_STEPS: u64 = 3;

    #[tonic::async_trait]
    impl Trainer for MockTrainer {
        async fn health_check(
            &self,
            _req: Request<HealthCheckRequest>,
        ) -> Result<Response<HealthCheckResponse>, Status> {
            Ok(Response::new(HealthCheckResponse {
                version: MOCK_VERSION.into(),
                capabilities: MOCK_CAPS.iter().map(|s| (*s).into()).collect(),
            }))
        }

        type StartTrainingStream = ReceiverStream<Result<TrainingProgress, Status>>;

        async fn start_training(
            &self,
            req: Request<TrainingRequest>,
        ) -> Result<Response<Self::StartTrainingStream>, Status> {
            let run_id = req.into_inner().run_id;
            let (tx, rx) = mpsc::channel(8);
            tokio::spawn(async move {
                // Init.
                let _ = tx
                    .send(Ok(TrainingProgress {
                        run_id: run_id.clone(),
                        phase: Some(Phase::Init(InitPhase {
                            base_model_resolved: "mock@test".into(),
                            total_steps: MOCK_STEPS,
                        })),
                    }))
                    .await;
                // Steps.
                for step in 1..=MOCK_STEPS {
                    let _ = tx
                        .send(Ok(TrainingProgress {
                            run_id: run_id.clone(),
                            phase: Some(Phase::Step(StepMetrics {
                                step,
                                loss: 2.0 - (step as f64) * 0.5,
                                grad_norm: 0.5,
                                tokens_per_second: 1000,
                            })),
                        }))
                        .await;
                }
                // Completion.
                let _ = tx
                    .send(Ok(TrainingProgress {
                        run_id,
                        phase: Some(Phase::Completion(Completion {
                            model_uri: "memory://mock/final".into(),
                            digest: "sha256:deadbeef".into(),
                            total_steps: MOCK_STEPS,
                        })),
                    }))
                    .await;
            });
            Ok(Response::new(ReceiverStream::new(rx)))
        }
    }

    async fn spin_mock_server() -> (SocketAddr, tokio::task::JoinHandle<()>) {
        // Bind to port 0 so the OS picks a free port — safe against
        // parallel test-run collisions.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let stream = tokio_stream::wrappers::TcpListenerStream::new(listener);
            Server::builder()
                .add_service(TrainerServer::new(MockTrainer))
                .serve_with_incoming(stream)
                .await
                .unwrap();
        });
        // Tiny yield so the server finishes binding before we connect.
        // One poll cycle is enough — `serve_with_incoming` is ready
        // before it awaits.
        tokio::task::yield_now().await;
        (addr, handle)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_check_round_trip() {
        let (addr, _server) = spin_mock_server().await;
        let mut client = TrainerClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let resp = client.health_check().await.expect("health_check");
        assert_eq!(resp.version, MOCK_VERSION);
        assert_eq!(resp.capabilities, vec!["cpu-dry-run".to_string()]);
    }

    /// Server backend that holds the call open for `delay` before
    /// responding. Used to prove the per-RPC deadline cancels.
    struct SlowMockTrainer {
        delay: Duration,
    }

    #[tonic::async_trait]
    impl Trainer for SlowMockTrainer {
        async fn health_check(
            &self,
            _req: Request<HealthCheckRequest>,
        ) -> Result<Response<HealthCheckResponse>, Status> {
            tokio::time::sleep(self.delay).await;
            Ok(Response::new(HealthCheckResponse {
                version: "slow".into(),
                capabilities: vec![],
            }))
        }

        type StartTrainingStream = ReceiverStream<Result<TrainingProgress, Status>>;

        async fn start_training(
            &self,
            _req: Request<TrainingRequest>,
        ) -> Result<Response<Self::StartTrainingStream>, Status> {
            unreachable!("SlowMockTrainer's StartTraining is not exercised");
        }
    }

    async fn spin_slow_server(delay: Duration) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let stream = tokio_stream::wrappers::TcpListenerStream::new(listener);
            Server::builder()
                .add_service(TrainerServer::new(SlowMockTrainer { delay }))
                .serve_with_incoming(stream)
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        (addr, handle)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_check_with_timeout_fires_on_slow_server() {
        // Server takes 2s to respond; the client deadline is 200ms.
        // Tonic enforces the deadline locally as well as propagating
        // it via `grpc-timeout`. Whichever fires first wins:
        // * client-side cancel → Code::Cancelled ("Timeout expired")
        // * server honoring grpc-timeout → Code::DeadlineExceeded
        // Both are valid evidence that the deadline is wired up; the
        // call must not block until the server responds.
        let (addr, _server) = spin_slow_server(Duration::from_secs(2)).await;
        let mut client = TrainerClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let started = std::time::Instant::now();
        let err = client
            .health_check_with_timeout(Duration::from_millis(200))
            .await
            .expect_err("must time out");
        let elapsed = started.elapsed();
        let status = match err {
            ClientError::Rpc(s) => s,
            ClientError::Endpoint(e) => panic!("expected Rpc error, got Endpoint: {e}"),
        };
        assert!(
            matches!(
                status.code(),
                tonic::Code::DeadlineExceeded | tonic::Code::Cancelled
            ),
            "expected DeadlineExceeded or Cancelled, got {:?}: {}",
            status.code(),
            status.message()
        );
        // Sanity-check the deadline actually fired close to the
        // requested time rather than waiting on the server's 2s
        // sleep — keeps a regression where the timeout silently
        // becomes a no-op from passing.
        assert!(
            elapsed < Duration::from_secs(1),
            "deadline didn't fire promptly: {elapsed:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn start_training_streams_expected_phases() {
        use tokio_stream::StreamExt;

        let (addr, _server) = spin_mock_server().await;
        let mut client = TrainerClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let req = TrainingRequest {
            run_id: "r-42".into(),
            base_model: "mock".into(),
            adapter: Some(AdapterConfig {
                kind: "lora".into(),
                r: 8,
                alpha: 16,
            }),
            dataset_ref: "mock.dataset".into(),
            epochs: 1,
            batch_size: 2,
            seed_material: "seed".into(),
        };
        let mut stream = client.start_training(req).await.expect("start_training");
        let mut events = Vec::new();
        while let Some(next) = stream.next().await {
            events.push(next.expect("stream item"));
        }
        // Expected: Init + 3 Step + Completion.
        assert_eq!(events.len(), 1 + MOCK_STEPS as usize + 1);
        assert!(matches!(events[0].phase, Some(Phase::Init(_))));
        for event in events.iter().skip(1).take(MOCK_STEPS as usize) {
            assert!(matches!(event.phase, Some(Phase::Step(_))));
        }
        assert!(matches!(
            events.last().unwrap().phase,
            Some(Phase::Completion(_))
        ));
        // run_id echoed on every event.
        assert!(events.iter().all(|e| e.run_id == "r-42"));
    }
}
