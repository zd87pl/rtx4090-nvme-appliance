"""CLI entry point for `python3 -m telemetry`."""

from __future__ import annotations

import argparse
import sys

from .gpu_probe import build_gpu_probe
from .server import create_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m telemetry",
        description="Run the loopback-only RTX 4090 MoE telemetry & health HTTP daemon.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=9108, help="Bind port (default: 9108)")
    parser.add_argument(
        "--probe",
        choices=("auto", "nvidia-smi", "mock"),
        default="auto",
        help="GPU probe backend (default: auto)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    probe = build_gpu_probe(args.probe)
    server = create_server(host=args.host, port=args.port, probe=probe)
    raw_host, port = server.server_address[0], server.server_address[1]
    host = raw_host.decode("utf-8", errors="replace") if isinstance(raw_host, bytes) else raw_host
    print(
        f"emoe-telemetry listening on http://{host}:{port} (probe={probe.probe_name})",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
