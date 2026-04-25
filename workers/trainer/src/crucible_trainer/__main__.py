"""``python -m crucible_trainer`` entry point.

Starts the gRPC server in the foreground and blocks until Ctrl-C.
Useful for local smoke tests and for a container entrypoint.
"""

from __future__ import annotations

import argparse
import logging
import sys

from crucible_trainer.server import TlsConfig, serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crucible-trainer",
        description="Crucible training worker — gRPC front for PyTorch.",
    )
    parser.add_argument(
        "--bind",
        default="127.0.0.1:50051",
        help="Address to bind (default: 127.0.0.1:50051).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    parser.add_argument(
        "--tls-server-cert",
        help="Path to the server certificate (PEM). Enables TLS when set.",
    )
    parser.add_argument(
        "--tls-server-key",
        help="Path to the server private key (PEM). Required with --tls-server-cert.",
    )
    parser.add_argument(
        "--tls-client-ca",
        help=(
            "Path to the CA bundle (PEM) used to verify client certs. "
            "Setting this enables mutual TLS — clients must present a cert "
            "signed by this CA."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    tls_cfg: TlsConfig | None = None
    if args.tls_server_cert or args.tls_server_key or args.tls_client_ca:
        if not (args.tls_server_cert and args.tls_server_key):
            parser.error(
                "--tls-server-cert and --tls-server-key are both required to enable TLS",
            )
        tls_cfg = TlsConfig(
            server_cert=args.tls_server_cert,
            server_key=args.tls_server_key,
            client_ca=args.tls_client_ca,
        )

    server = serve(bind_address=args.bind, tls=tls_cfg)
    mode = (
        "mtls"
        if tls_cfg and tls_cfg.client_ca
        else ("tls" if tls_cfg else "insecure")
    )
    print(f"listening on {args.bind} ({mode}; Ctrl-C to stop)", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("shutting down...", flush=True)
        server.stop(grace=2.0).wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
