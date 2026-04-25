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

use tonic::transport::{Channel, Endpoint};
use tonic::Streaming;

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

    /// Call `HealthCheck` and return the response. Use on connect to
    /// confirm the worker version + capabilities before dispatching
    /// real work.
    #[tracing::instrument(level = "debug", skip_all)]
    pub async fn health_check(&mut self) -> Result<HealthCheckResponse, ClientError> {
        let resp = self.inner.health_check(HealthCheckRequest {}).await?;
        let body = resp.into_inner();
        tracing::debug!(version = %body.version, capabilities = ?body.capabilities, "health ok");
        Ok(body)
    }

    /// Call `StartTraining` and return the progress stream.
    ///
    /// Consumer pattern — the stream yields `Result<TrainingProgress>`
    /// until the worker closes it (terminal `completion` or `failure`
    /// event, or transport error).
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
