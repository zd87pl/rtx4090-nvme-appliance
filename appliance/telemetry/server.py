"""Loopback-bound stdlib ThreadingHTTPServer for emoe telemetry."""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .gpu_probe import CachedGpuProbe, GpuProbe, GpuSnapshot, NvidiaSmiProbe, build_gpu_probe
from .metrics import MetricsStore

MAX_INGEST_BYTES = 65_536
PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"


class TelemetryHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared metrics store and GPU probe."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: MetricsStore,
        probe: GpuProbe,
    ) -> None:
        self.store = store
        self.probe = probe
        super().__init__(server_address, TelemetryRequestHandler)

    def server_close(self) -> None:
        close_fn = getattr(self.probe, "close", None)
        if callable(close_fn):
            close_fn()
        super().server_close()


class TelemetryRequestHandler(BaseHTTPRequestHandler):
    """Serves /health, /metrics, /metrics.json, and POST /ingest."""

    server: TelemetryHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout/stderr quiet under systemd & pytest unless debugging.
        return

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        self._send_bytes(status, JSON_CONTENT_TYPE, raw)

    def _sample_gpu_safe(self) -> GpuSnapshot:
        try:
            return self.server.probe.sample()
        except Exception as exc:
            return GpuSnapshot(
                name=f"probe-error: {type(exc).__name__}",
                vram_used_bytes=0,
                vram_total_bytes=0,
                temperature_c=0.0,
                power_watts=0.0,
                utilization_ratio=0.0,
                pcie_rx_bytes_per_s=0.0,
                pcie_tx_bytes_per_s=0.0,
                pcie_gen=0,
                pcie_width=0,
                probe_source=f"{self.server.probe.probe_name}:error",
            )

    def _wants_json(self, query: dict[str, list[str]]) -> bool:
        fmt_values = query.get("format", [])
        if any(v.lower() == "json" for v in fmt_values):
            return True
        accept = self.headers.get("Accept", "").lower()
        return "application/json" in accept and "text/plain" not in accept

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        path = parsed.path

        if path == "/health":
            eng = self.server.store.get_engine_metrics()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "active_model": eng.active_model,
                    "active_backend": eng.active_backend,
                    "gpu_probe": self.server.probe.probe_name,
                    "uptime_s": round(self.server.store.uptime_seconds(), 3),
                },
            )
            return

        if path == "/metrics.json":
            gpu = self._sample_gpu_safe()
            self._send_json(HTTPStatus.OK, self.server.store.snapshot(gpu))
            return

        if path == "/metrics":
            gpu = self._sample_gpu_safe()
            if self._wants_json(query):
                self._send_json(HTTPStatus.OK, self.server.store.snapshot(gpu))
            else:
                text = self.server.store.render_prometheus(gpu).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, PROMETHEUS_CONTENT_TYPE, text)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/ingest":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing Content-Length header"})
            return
        try:
            content_len = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return
        if content_len < 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Negative Content-Length header"})
            return
        if content_len > MAX_INGEST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Payload exceeds maximum size of {MAX_INGEST_BYTES} bytes"},
            )
            return

        body = self.rfile.read(content_len)
        if len(body) > MAX_INGEST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Payload exceeds maximum size of {MAX_INGEST_BYTES} bytes"},
            )
            return

        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        try:
            updated = self.server.store.update(decoded)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, {"status": "ok", "updated": updated})


def create_server(
    host: str = "127.0.0.1",
    port: int = 9108,
    *,
    probe: GpuProbe | None = None,
    store: MetricsStore | None = None,
    cache_interval_s: float = 1.0,
) -> TelemetryHTTPServer:
    """Create a configured TelemetryHTTPServer instance.

    Real `NvidiaSmiProbe` instances are wrapped in a background `CachedGpuProbe`
    so HTTP `/metrics` scrapes never block on `nvidia-smi` / `dmon`.
    """
    resolved_probe = probe if probe is not None else build_gpu_probe("auto")
    if isinstance(resolved_probe, NvidiaSmiProbe):
        resolved_probe = CachedGpuProbe(resolved_probe, interval_s=cache_interval_s)
    resolved_store = store if store is not None else MetricsStore()
    return TelemetryHTTPServer((host, port), resolved_store, resolved_probe)
