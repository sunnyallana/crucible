"""gRPC ``Trainer`` service implementation.

Phase 1 scaffolding slice — the worker exposes the full
``crucible.trainer.v1.Trainer`` contract but ships a **CPU dry-run**
backend: HealthCheck reports honest capabilities, and StartTraining
emits a scripted sequence of progress events with no real model
involved. Real training (torch + transformers + peft) arrives in a
follow-up slice gated on a GPU box.

The dry-run backend is load-bearing for development: it lets the
Rust-side orchestrator and test suite exercise the whole
request/response streaming shape without a CUDA device, and keeps CI
green on CPU-only runners.
"""

from __future__ import annotations

import hashlib
import logging
import time
from concurrent import futures
from dataclasses import dataclass
from typing import Iterable

import grpc

from crucible_trainer import __version__
from crucible_trainer.generated import crucible_trainer_v1_pb2 as pb
from crucible_trainer.generated import crucible_trainer_v1_pb2_grpc as pb_grpc


LOG = logging.getLogger(__name__)

# Capabilities the scripted backend honestly advertises. Real-training
# variants will extend this list (cuda, lora, qlora, full-finetune).
_CPU_DRY_RUN_CAPS = ("cpu-dry-run",)

# Scripted schedule for the mock run. Enough events to exercise every
# TrainingProgress variant (Init, Step, Checkpoint, Completion).
_DRY_RUN_STEPS = 5
_DRY_RUN_CHECKPOINT_EVERY = 5  # one checkpoint at the end
_DRY_RUN_TOKENS_PER_SECOND = 2500
_DRY_RUN_INITIAL_LOSS = 2.30
_DRY_RUN_LOSS_STEP = 0.15
_DRY_RUN_GRAD_NORM = 0.85


@dataclass(frozen=True)
class DryRunConfig:
    """Knobs for the dry-run backend, bundled so tests can override."""

    total_steps: int = _DRY_RUN_STEPS
    checkpoint_every: int = _DRY_RUN_CHECKPOINT_EVERY
    step_sleep_seconds: float = 0.0  # no artificial delay by default


class TrainerServicer(pb_grpc.TrainerServicer):
    """Stub backend. Real trainer subclasses this and overrides
    ``StartTraining``."""

    def __init__(self, dry_run: DryRunConfig | None = None) -> None:
        self._dry_run = dry_run or DryRunConfig()

    # ---- HealthCheck ------------------------------------------------

    def HealthCheck(
        self, request: pb.HealthCheckRequest, context: grpc.ServicerContext
    ) -> pb.HealthCheckResponse:
        del request, context  # unused by the stub
        return pb.HealthCheckResponse(
            version=f"{__version__}-cpu-stub",
            capabilities=list(_CPU_DRY_RUN_CAPS),
        )

    # ---- StartTraining ---------------------------------------------

    def StartTraining(
        self, request: pb.TrainingRequest, context: grpc.ServicerContext
    ) -> Iterable[pb.TrainingProgress]:
        run_id = request.run_id
        cfg = self._dry_run

        LOG.info(
            "dry-run training run=%s base=%s adapter=%s/%d/%d epochs=%d",
            run_id,
            request.base_model,
            request.adapter.kind,
            request.adapter.r,
            request.adapter.alpha,
            request.epochs,
        )

        # Init — echo back the (pretend-)resolved base model. The real
        # trainer replaces this with the HuggingFace revision pin.
        yield pb.TrainingProgress(
            run_id=run_id,
            init=pb.InitPhase(
                base_model_resolved=f"{request.base_model}@dry-run",
                total_steps=cfg.total_steps,
            ),
        )

        # Step loop — scripted metrics. Loss decays linearly from
        # _DRY_RUN_INITIAL_LOSS by _DRY_RUN_LOSS_STEP per step so the
        # sequence looks plausible to a human reading the log.
        for step in range(1, cfg.total_steps + 1):
            if cfg.step_sleep_seconds:
                time.sleep(cfg.step_sleep_seconds)
            loss = max(
                0.0,
                _DRY_RUN_INITIAL_LOSS - (step * _DRY_RUN_LOSS_STEP),
            )
            yield pb.TrainingProgress(
                run_id=run_id,
                step=pb.StepMetrics(
                    step=step,
                    loss=loss,
                    grad_norm=_DRY_RUN_GRAD_NORM,
                    tokens_per_second=_DRY_RUN_TOKENS_PER_SECOND,
                ),
            )
            if step % cfg.checkpoint_every == 0:
                yield pb.TrainingProgress(
                    run_id=run_id,
                    checkpoint=pb.Checkpoint(
                        step=step,
                        checkpoint_uri=_dry_run_checkpoint_uri(run_id, step),
                    ),
                )

        # Completion — synthesize a plausible model URI + content digest.
        yield pb.TrainingProgress(
            run_id=run_id,
            completion=pb.Completion(
                model_uri=f"memory://dry-run/{run_id}/final.safetensors",
                digest=_dry_run_digest(run_id, cfg.total_steps),
                total_steps=cfg.total_steps,
            ),
        )


def _dry_run_checkpoint_uri(run_id: str, step: int) -> str:
    return f"memory://dry-run/{run_id}/ckpt-{step:06d}.safetensors"


def _dry_run_digest(run_id: str, total_steps: int) -> str:
    """SHA-256 over a deterministic payload so two dry runs with the
    same inputs produce byte-identical digests — keeps the scaffolding
    aligned with the audit-pack byte-reproducibility invariant."""
    payload = f"dry-run|{run_id}|{total_steps}".encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class TlsConfig:
    """Server-side mTLS material.

    Paths are read at ``serve()`` call time, not stored. ``client_ca``
    presence implies mutual TLS (``require_client_auth=True``); when
    omitted, the server runs in server-only TLS mode and any client
    can connect without presenting a cert.
    """

    server_cert: str
    server_key: str
    client_ca: str | None = None


def serve(
    bind_address: str = "127.0.0.1:50051",
    tls: TlsConfig | None = None,
) -> grpc.Server:
    """Create and start a gRPC server bound to ``bind_address``.

    Returns the running ``grpc.Server`` so callers can ``stop()`` it.
    Uses a thread-pool executor — the scripted backend is blocking and
    streaming, so threads are simpler than asyncio here.

    When ``tls`` is supplied the server binds with TLS credentials.
    A non-``None`` ``tls.client_ca`` enables mutual TLS — clients
    must present a cert signed by that CA. ``None`` falls back to a
    plain ``add_insecure_port`` call (development default).
    """
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_TrainerServicer_to_server(TrainerServicer(), server)
    if tls is None:
        server.add_insecure_port(bind_address)
    else:
        with open(tls.server_cert, "rb") as f:
            cert_pem = f.read()
        with open(tls.server_key, "rb") as f:
            key_pem = f.read()
        client_ca_pem: bytes | None = None
        if tls.client_ca is not None:
            with open(tls.client_ca, "rb") as f:
                client_ca_pem = f.read()
        creds = grpc.ssl_server_credentials(
            [(key_pem, cert_pem)],
            root_certificates=client_ca_pem,
            require_client_auth=client_ca_pem is not None,
        )
        server.add_secure_port(bind_address, creds)
        LOG.info(
            "TLS enabled (mutual=%s) for %s",
            client_ca_pem is not None,
            bind_address,
        )
    server.start()
    LOG.info("trainer gRPC server listening on %s", bind_address)
    return server
