"""``python -m crucible_trainer`` entry point.

Starts the gRPC server in the foreground and blocks until Ctrl-C.
Useful for local smoke tests and for a container entrypoint.
"""

from __future__ import annotations

import argparse
import logging
import sys

from crucible_trainer.server import serve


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
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = serve(bind_address=args.bind)
    print(f"listening on {args.bind} (Ctrl-C to stop)", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("shutting down...", flush=True)
        server.stop(grace=2.0).wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
