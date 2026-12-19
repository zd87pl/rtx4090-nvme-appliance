"""Markdown and versioned JSON report writers for `appliance/bench`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.0f}%"


def render_markdown(report_data: dict[str, Any]) -> str:
    """Render a schema-v1 benchmark report as a Markdown comparison table."""
    cfg = report_data.get("config", {})
    mode = "mock" if report_data.get("mock") else "live"
    lines = [
        "# RTX 4090 MoE Inference Benchmark Report",
        "",
        f"- **Schema Version:** `{report_data.get('schema_version', 1)}`",
        f"- **Generated (UTC):** `{report_data.get('generated_at', '')}`",
        f"- **Mode:** `{mode}`",
        f"- **Config:** `max_tokens={cfg.get('max_tokens', 0)}`, `warmup={cfg.get('warmup', 0)}`, `runs={cfg.get('runs', 0)}`",
        "",
        "| Backend | Model | Source | TTFT p50 / p95 (ms) | Prefill tok/s | Decode tok/s | VRAM / RAM / NVMe | NVMe MB/s | Spec Speedup |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report_data.get("results", []):
        tier_str = (
            f"{_fmt_pct(float(row.get('vram_hit_ratio', 0.0)))} / "
            f"{_fmt_pct(float(row.get('ram_hit_ratio', 0.0)))} / "
            f"{_fmt_pct(float(row.get('nvme_hit_ratio', 0.0)))}"
        )
        ttft_str = f"{float(row.get('ttft_p50_ms', 0.0)):.1f} / {float(row.get('ttft_p95_ms', 0.0)):.1f}"
        lines.append(
            f"| `{row.get('backend', '')}` "
            f"| `{row.get('model', '')}` "
            f"| `{row.get('source', '')}` "
            f"| {ttft_str} "
            f"| {float(row.get('prefill_tok_s', 0.0)):.1f} "
            f"| {float(row.get('decode_tok_s', 0.0)):.2f} "
            f"| {tier_str} "
            f"| {float(row.get('nvme_throughput_mb_s', 0.0)):.1f} "
            f"| {float(row.get('speculative_speedup', 1.0)):.2f}x |"
        )

    errors_present = [r for r in report_data.get("results", []) if r.get("errors")]
    if errors_present:
        lines.extend(["", "## Errors", ""])
        for row in errors_present:
            for err in row["errors"]:
                lines.append(f"- `{row.get('backend', '')}`: {err}")

    lines.append("")
    return "\n".join(lines)


def write_reports(report_data: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write `bench-<timestamp>.json` and `bench-<timestamp>.md` into output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_path / f"bench-{ts}.json"
    md_path = out_path / f"bench-{ts}.md"
    json_path.write_text(json.dumps(report_data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report_data), encoding="utf-8")
    return json_path, md_path
