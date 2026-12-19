"""Stdlib benchmark harness comparing RTX 4090 MoE inference backends."""

from .adapters import BackendTarget, TrialResult, default_targets, parse_emoe_sim_json, parse_sse_stream
from .report import render_markdown, write_reports
from .runner import SCHEMA_VERSION, BackendSummary, run_benchmark_matrix

__all__ = [
    "SCHEMA_VERSION",
    "BackendSummary",
    "BackendTarget",
    "TrialResult",
    "default_targets",
    "parse_emoe_sim_json",
    "parse_sse_stream",
    "render_markdown",
    "run_benchmark_matrix",
    "write_reports",
]
