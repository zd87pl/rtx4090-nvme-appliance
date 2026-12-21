"""CLI entry point for `python3 -m bench`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .adapters import BackendTarget, default_targets
from .report import render_markdown, write_reports
from .runner import DEFAULT_PROMPTS, run_benchmark_matrix


def _load_config_targets(config_path: str) -> tuple[list[BackendTarget], list[str] | None]:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    targets_raw = raw.get("targets", [])
    targets = [
        BackendTarget(
            backend=str(item["backend"]),
            model=str(item["model"]),
            kind=str(item.get("kind", "http")),
            workload=str(item.get("workload", "zipf-markov")),
        )
        for item in targets_raw
    ]
    prompts_raw = raw.get("prompts")
    prompts = [str(p) for p in prompts_raw] if isinstance(prompts_raw, list) else None
    return targets, prompts


def _load_prompts(prompts_arg: list[str] | None) -> list[str]:
    if not prompts_arg:
        return list(DEFAULT_PROMPTS)
    if len(prompts_arg) == 1 and Path(prompts_arg[0]).is_file():
        loaded = json.loads(Path(prompts_arg[0]).read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            return [str(p) for p in loaded]
    return prompts_arg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench",
        description="Benchmark RTX 4090 MoE inference backends and output Markdown + JSON reports.",
    )
    parser.add_argument("--config", help="Optional JSON benchmark config file")
    parser.add_argument(
        "--backends",
        help="Comma-separated filter (e.g. open-jet,llama.cpp,xolotl,colibri,emoe)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="llama-swap HTTP base URL")
    parser.add_argument(
        "--prompts",
        action="append",
        help="Prompt string (repeatable) or path to a JSON array file",
    )
    parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens per trial (default: 128)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per backend (default: 1)")
    parser.add_argument("--runs", type=int, default=3, help="Timed runs per backend (default: 3)")
    parser.add_argument("--mock", action="store_true", help="Run deterministic mock matrix (macOS/CI)")
    parser.add_argument("--emoe-bin", help="Path to compiled `emoe` binary for `emoe sim --json`")
    parser.add_argument("--telemetry-url", help="Optional telemetry ingest URL (e.g. http://127.0.0.1:9108/ingest)")
    parser.add_argument("--output-dir", default="bench-results", help="Directory for Markdown/JSON reports")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    targets = default_targets()
    config_prompts: list[str] | None = None
    if args.config:
        targets, config_prompts = _load_config_targets(args.config)

    if args.backends:
        wanted = {name.strip() for name in args.backends.split(",") if name.strip()}
        targets = [t for t in targets if t.backend in wanted]
        if not targets:
            print(f"No matching backends for --backends={args.backends!r}", file=sys.stderr)
            return 2

    prompts = config_prompts if (config_prompts and not args.prompts) else _load_prompts(args.prompts)
    emoe_bin = args.emoe_bin or os.environ.get("EMOE_BIN") or None

    report = run_benchmark_matrix(
        targets=targets,
        prompts=prompts,
        max_tokens=args.max_tokens,
        warmup=args.warmup,
        runs=args.runs,
        mock=args.mock,
        base_url=args.base_url,
        emoe_bin=emoe_bin,
        telemetry_url=args.telemetry_url,
    )
    json_path, md_path = write_reports(report, args.output_dir)
    print(render_markdown(report))
    print(f"Wrote JSON report: {json_path}", file=sys.stderr)
    print(f"Wrote Markdown report: {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
