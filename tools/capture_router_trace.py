#!/usr/bin/env python3
"""Capture, convert, validate, and summarize MoE router traces for `emoe sim --trace`.

Pure Python stdlib. Supports JSONL, CSV, and llama.cpp-style router debug stdout logs,
plus deterministic sample fixture generation (`--generate-sample`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Optional

TRACE_SCHEMA = "emoe-router-trace"
TRACE_SCHEMA_VERSION = 1


class _SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


def _build_zipf_cdf(n: int, alpha: float = 1.25) -> list[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    acc = 0.0
    cdf = []
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_cdf(cdf: list[float], u: float) -> int:
    for i, p in enumerate(cdf):
        if u <= p:
            return i
    return len(cdf) - 1


def generate_sample_records(
    *,
    num_tokens: int = 32,
    num_layers: int = 8,
    num_experts: int = 16,
    top_k: int = 2,
    pattern: str = "zipf-markov",
    seed: int = 42,
) -> list[dict[str, Any]]:
    if num_tokens <= 0 or num_layers <= 0 or num_experts <= 0 or top_k <= 0:
        raise ValueError("num_tokens, num_layers, num_experts, top_k must all be >= 1")
    k = min(top_k, num_experts)
    rng = _SplitMix64(seed)
    cdf = _build_zipf_cdf(num_experts, 1.25)
    next_primary = [
        [((e + (l % 3) + 1) % num_experts) for e in range(num_experts)]
        for l in range(num_layers)
    ]

    records: list[dict[str, Any]] = []
    for t in range(num_tokens):
        phase_off = (num_experts // 2) if (pattern == "phase-shift" and t >= num_tokens // 2) else 0
        prev_active: list[int] = []
        for l in range(num_layers):
            active: list[int] = []
            if pattern in ("zipf-markov", "phase-shift"):
                if l > 0:
                    for src in prev_active:
                        if len(active) >= k:
                            break
                        if rng.next_f64() < 0.74:
                            cand = (next_primary[l - 1][src] + phase_off) % num_experts
                            if cand not in active:
                                active.append(cand)
                while len(active) < k:
                    cand = (_sample_cdf(cdf, rng.next_f64()) + phase_off) % num_experts
                    if cand not in active:
                        active.append(cand)
            elif pattern == "uniform-adversarial":
                while len(active) < k:
                    cand = rng.next_u64() % num_experts
                    if cand not in active:
                        active.append(cand)
            else:
                raise ValueError(f"unknown sample pattern {pattern!r}")
            prev_active = list(active)
            records.append({"token": t, "layer": l, "expert_ids": active})
    return records


def _parse_int_field(val: Any, name: str, line_no: int) -> int:
    if isinstance(val, bool):
        raise ValueError(f"line {line_no}: '{name}' must be an integer (got bool)")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"line {line_no}: '{name}' must be >= 0 (got {val})")
        return val
    if isinstance(val, str) and re.fullmatch(r"\d+", val.strip()):
        return int(val.strip())
    raise ValueError(f"line {line_no}: '{name}' must be a non-negative integer (got {val!r})")


def _parse_expert_list(raw: Any, line_no: int) -> list[int]:
    if isinstance(raw, list):
        items = [_parse_int_field(x, "expert_ids[]", line_no) for x in raw]
    elif isinstance(raw, str):
        toks = [t for t in re.split(r"[\s,;|\[\]]+", raw.strip()) if t]
        items = [_parse_int_field(t, "expert_ids[]", line_no) for t in toks]
    else:
        raise ValueError(f"line {line_no}: 'expert_ids' must be a list or string")
    if not items:
        raise ValueError(f"line {line_no}: 'expert_ids' must not be empty")
    return items


def detect_format(text: str) -> str:
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            return "jsonl"
        low = line.lower()
        if "," in line and "token" in low and "layer" in low:
            return "csv"
        return "llamacpp"
    raise ValueError("input trace is empty")


def parse_jsonl_records(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"line {idx}: expected JSON object")
        if obj.get("schema") == TRACE_SCHEMA or obj.get("type") == "meta":
            continue
        tok_raw = next((obj[k] for k in ("token", "tok", "step", "token_idx") if k in obj), None)
        lay_raw = next((obj[k] for k in ("layer", "layer_id", "blk") if k in obj), None)
        exp_raw = next((obj[k] for k in ("expert_ids", "experts", "selected_experts") if k in obj), None)
        if tok_raw is None or lay_raw is None or exp_raw is None:
            raise ValueError(f"line {idx}: missing required token/layer/expert_ids field")
        records.append(
            {
                "token": _parse_int_field(tok_raw, "token", idx),
                "layer": _parse_int_field(lay_raw, "layer", idx),
                "expert_ids": _parse_expert_list(exp_raw, idx),
            }
        )
    return records


def parse_csv_records(text: str) -> list[dict[str, Any]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("CSV input is empty")
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames:
        raise ValueError("CSV input missing header row")
    fields = [f.strip() for f in reader.fieldnames]
    exp_cols = [f for f in fields if re.fullmatch(r"e\d+|expert_\d+", f)]
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(reader, start=2):
        tok_raw = row.get("token") if row.get("token") is not None else row.get("tok")
        lay_raw = row.get("layer") if row.get("layer") is not None else row.get("layer_id")
        if tok_raw is None or lay_raw is None:
            raise ValueError(f"line {idx}: CSV row missing token or layer")
        if row.get("expert_ids") is not None:
            exp_ids = _parse_expert_list(row["expert_ids"], idx)
        elif row.get("experts") is not None:
            exp_ids = _parse_expert_list(row["experts"], idx)
        elif exp_cols:
            exp_ids = [
                _parse_int_field(row[c], c, idx)
                for c in exp_cols
                if row.get(c) is not None and row[c].strip() != ""
            ]
            if not exp_ids:
                raise ValueError(f"line {idx}: CSV expert columns are empty")
        else:
            raise ValueError(f"line {idx}: CSV missing expert_ids/experts/eN columns")
        records.append(
            {
                "token": _parse_int_field(tok_raw, "token", idx),
                "layer": _parse_int_field(lay_raw, "layer", idx),
                "expert_ids": exp_ids,
            }
        )
    return records


_LLAMACPP_PATTERNS = (
    # e.g. "token 0 layer 3 experts: 1 5 12 44"
    re.compile(
        r"\btok(?:en)?[\s=]+(?P<tok>\d+)\b.*?\bl(?:ayer)?[\s=]+(?P<lay>\d+)\b.*?\b(?:expert_ids|experts|selected)[\s:=]+\[?(?P<exp>[0-9,\s;]+)\]?",
        re.IGNORECASE,
    ),
    # e.g. "blk.3.ffn_moe_gate: tok=0 experts=[1, 5, 12]"
    re.compile(
        r"\bblk\.(?P<lay>\d+)\b.*?\btok(?:en)?[\s=]+(?P<tok>\d+)\b.*?\b(?:expert_ids|experts|selected)[\s:=]+\[?(?P<exp>[0-9,\s;]+)\]?",
        re.IGNORECASE,
    ),
    # e.g. "layer=3 token=0 experts=[1,5]"
    re.compile(
        r"\bl(?:ayer)?[\s=]+(?P<lay>\d+)\b.*?\btok(?:en)?[\s=]+(?P<tok>\d+)\b.*?\b(?:expert_ids|experts|selected)[\s:=]+\[?(?P<exp>[0-9,\s;]+)\]?",
        re.IGNORECASE,
    ),
)


def parse_llamacpp_records(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        matched = None
        for pat in _LLAMACPP_PATTERNS:
            m = pat.search(line)
            if m:
                matched = m
                break
        if not matched:
            continue
        records.append(
            {
                "token": _parse_int_field(matched.group("tok"), "token", idx),
                "layer": _parse_int_field(matched.group("lay"), "layer", idx),
                "expert_ids": _parse_expert_list(matched.group("exp"), idx),
            }
        )
    return records


def validate_and_normalize_records(
    records: list[dict[str, Any]],
    *,
    num_layers: Optional[int] = None,
    num_experts: Optional[int] = None,
    require_complete_layers: bool = True,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Validate bounds, uniqueness, and completeness; return sorted canonical records."""
    if not records:
        raise ValueError("router trace contains zero records")

    seen_pairs: set[tuple[int, int]] = set()
    by_token: dict[int, dict[int, list[int]]] = defaultdict(dict)
    max_layer = 0
    max_expert = 0
    max_top_k = 0

    for i, rec in enumerate(records, start=1):
        t = _parse_int_field(rec["token"], "token", i)
        l = _parse_int_field(rec["layer"], "layer", i)
        exps = _parse_expert_list(rec["expert_ids"], i)
        if len(set(exps)) != len(exps):
            raise ValueError(f"record {i}: duplicate expert_id in (token={t}, layer={l}): {exps}")
        pair = (t, l)
        if pair in seen_pairs:
            raise ValueError(f"record {i}: duplicate entry for (token={t}, layer={l})")
        seen_pairs.add(pair)
        max_layer = max(max_layer, l)
        max_expert = max(max_expert, max(exps))
        max_top_k = max(max_top_k, len(exps))
        by_token[t][l] = exps

    eff_layers = num_layers if num_layers is not None else (max_layer + 1)
    eff_experts = num_experts if num_experts is not None else (max_expert + 1)
    if eff_layers < 1 or eff_experts < 1:
        raise ValueError("num_layers and num_experts must be >= 1")
    if max_layer >= eff_layers:
        raise ValueError(f"layer {max_layer} out of bounds for num_layers={eff_layers}")
    if max_expert >= eff_experts:
        raise ValueError(f"expert_id {max_expert} out of bounds for num_experts={eff_experts}")

    required_layers = num_layers if num_layers is not None else (max_layer + 1)
    normalized: list[dict[str, Any]] = []
    for tok in sorted(by_token):
        layer_map = by_token[tok]
        if require_complete_layers:
            for l in range(required_layers):
                if l not in layer_map:
                    raise ValueError(
                        f"incomplete token {tok}: missing layer {l} (expected 0..{required_layers - 1})"
                    )
        for l in sorted(layer_map):
            normalized.append({"token": tok, "layer": l, "expert_ids": layer_map[l]})

    return normalized, eff_layers, eff_experts, max_top_k


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def compute_trace_stats(
    records: list[dict[str, Any]],
    num_layers: int,
    num_experts: int,
    top_n_hot: int = 5,
) -> dict[str, Any]:
    """Compute per-layer entropy, hot experts, worst-layer skew, and cross-token layer reuse."""
    by_layer: list[Counter[int]] = [Counter() for _ in range(num_layers)]
    global_counts: Counter[tuple[int, int]] = Counter()
    by_token: dict[int, dict[int, set[int]]] = defaultdict(dict)
    k_values: list[int] = []

    for rec in records:
        t = int(rec["token"])
        l = int(rec["layer"])
        exps = [int(e) for e in rec["expert_ids"]]
        k_values.append(len(exps))
        by_token[t][l] = set(exps)
        for e in exps:
            by_layer[l][e] += 1
            global_counts[(l, e)] += 1

    max_entropy = math.log2(num_experts) if num_experts > 1 else 0.0
    per_layer_entropy: list[float] = []
    top_hot_per_layer: list[list[dict[str, Any]]] = []
    worst_layer_idx = 0
    worst_top1_share = -1.0
    worst_norm_skew = -1.0

    for l in range(num_layers):
        counts = by_layer[l]
        tot = sum(counts.values())
        if tot == 0:
            per_layer_entropy.append(0.0)
            top_hot_per_layer.append([])
            continue
        entropy = 0.0
        for c in counts.values():
            p = c / tot
            entropy -= p * math.log2(p)
        per_layer_entropy.append(round(entropy, 6))
        top1_share = counts.most_common(1)[0][1] / tot
        norm_skew = (1.0 - (entropy / max_entropy)) if max_entropy > 0.0 else 0.0
        if top1_share > worst_top1_share:
            worst_top1_share = top1_share
            worst_layer_idx = l
            worst_norm_skew = norm_skew
        top_hot_per_layer.append(
            [
                {"expert_id": e, "count": c, "fraction": round(c / tot, 6)}
                for e, c in counts.most_common(top_n_hot)
            ]
        )

    active_entropies = [h for l, h in enumerate(per_layer_entropy) if by_layer[l]]
    tokens_sorted = sorted(by_token)
    reuse_samples: list[float] = []
    for prev_t, cur_t in zip(tokens_sorted, tokens_sorted[1:]):
        prev_layers = by_token[prev_t]
        cur_layers = by_token[cur_t]
        for l, cur_set in cur_layers.items():
            prev_set = prev_layers.get(l)
            if prev_set and cur_set:
                reuse_samples.append(len(cur_set & prev_set) / len(cur_set))

    reuse_sorted = sorted(reuse_samples)
    total_activations = sum(k_values)
    global_hot = [
        {"layer": l, "expert_id": e, "count": c, "fraction": round(c / max(total_activations, 1), 6)}
        for (l, e), c in global_counts.most_common(top_n_hot)
    ]

    return {
        "num_tokens": len(tokens_sorted),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_records": len(records),
        "min_top_k": min(k_values),
        "max_top_k": max(k_values),
        "mean_top_k": round(sum(k_values) / len(k_values), 6),
        "per_layer_entropy_bits": per_layer_entropy,
        "mean_entropy_bits": round(sum(active_entropies) / max(len(active_entropies), 1), 6),
        "min_entropy_bits": round(min(active_entropies) if active_entropies else 0.0, 6),
        "max_entropy_bits": round(max(active_entropies) if active_entropies else 0.0, 6),
        "top_hot_experts": top_hot_per_layer,
        "global_top_hot_experts": global_hot,
        "worst_layer_skew": {
            "layer": worst_layer_idx,
            "top1_share": round(max(worst_top1_share, 0.0), 6),
            "normalized_skew": round(max(worst_norm_skew, 0.0), 6),
        },
        "mean_layer_reuse": round(sum(reuse_samples) / len(reuse_samples), 6) if reuse_samples else 0.0,
        "p99_layer_reuse": round(_percentile(reuse_sorted, 99.0), 6) if reuse_sorted else 0.0,
    }


def format_canonical_jsonl(
    records: list[dict[str, Any]],
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    source: str,
    include_meta: bool = True,
) -> str:
    lines: list[str] = []
    if include_meta:
        meta = {
            "schema": TRACE_SCHEMA,
            "schema_version": TRACE_SCHEMA_VERSION,
            "source": source,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "top_k": top_k,
        }
        lines.append(json.dumps(meta, separators=(",", ":")))
    for rec in records:
        lines.append(
            json.dumps(
                {
                    "token": int(rec["token"]),
                    "layer": int(rec["layer"]),
                    "expert_ids": [int(e) for e in rec["expert_ids"]],
                },
                separators=(",", ":"),
            )
        )
    return "\n".join(lines) + "\n"


def convert_text(
    text: str,
    *,
    fmt: str = "auto",
    num_layers: Optional[int] = None,
    num_experts: Optional[int] = None,
    require_complete_layers: bool = True,
    source: str = "converted",
    include_meta: bool = True,
) -> tuple[str, dict[str, Any]]:
    eff_fmt = detect_format(text) if fmt == "auto" else fmt
    if eff_fmt == "jsonl":
        raw_records = parse_jsonl_records(text)
    elif eff_fmt == "csv":
        raw_records = parse_csv_records(text)
    elif eff_fmt == "llamacpp":
        raw_records = parse_llamacpp_records(text)
    else:
        raise ValueError(f"unsupported input format {eff_fmt!r}")

    records, eff_layers, eff_experts, max_top_k = validate_and_normalize_records(
        raw_records,
        num_layers=num_layers,
        num_experts=num_experts,
        require_complete_layers=require_complete_layers,
    )
    stats = compute_trace_stats(records, eff_layers, eff_experts)
    jsonl = format_canonical_jsonl(
        records,
        num_layers=eff_layers,
        num_experts=eff_experts,
        top_k=max_top_k,
        source=f"{source}:{eff_fmt}",
        include_meta=include_meta,
    )
    return jsonl, stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert/generate MoE router traces for emoe sim --trace")
    p.add_argument("--input", "-i", type=Path, default=None, help="Input log path (or '-' for stdin)")
    p.add_argument("--output", "-o", type=Path, default=None, help="Output canonical JSONL path (default stdout)")
    p.add_argument("--format", choices=["auto", "jsonl", "csv", "llamacpp"], default="auto")
    p.add_argument("--layers", type=int, default=None, help="Expected num_layers bound")
    p.add_argument("--experts", type=int, default=None, help="Expected num_experts bound")
    p.add_argument("--allow-incomplete", action="store_true", help="Allow tokens missing some layer IDs")
    p.add_argument("--no-meta", action="store_true", help="Omit leading emoe-router-trace metadata line")
    p.add_argument("--stats-out", type=Path, default=None, help="Write trace summary stats JSON to path")
    p.add_argument("--print-stats", action="store_true", help="Print summary statistics JSON to stderr")
    p.add_argument("--generate-sample", action="store_true", help="Generate deterministic fixture trace")
    p.add_argument(
        "--pattern",
        choices=["zipf-markov", "phase-shift", "uniform-adversarial"],
        default="zipf-markov",
    )
    p.add_argument("--tokens", type=int, default=32, help="Token count for --generate-sample")
    p.add_argument("--top-k", type=int, default=2, help="Experts per layer for --generate-sample")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed for --generate-sample")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.generate_sample:
        layers = args.layers if args.layers is not None else 8
        experts = args.experts if args.experts is not None else 16
        raw_records = generate_sample_records(
            num_tokens=args.tokens,
            num_layers=layers,
            num_experts=experts,
            top_k=args.top_k,
            pattern=args.pattern,
            seed=args.seed,
        )
        records, eff_l, eff_e, max_k = validate_and_normalize_records(
            raw_records, num_layers=layers, num_experts=experts, require_complete_layers=True
        )
        stats = compute_trace_stats(records, eff_l, eff_e)
        jsonl = format_canonical_jsonl(
            records,
            num_layers=eff_l,
            num_experts=eff_e,
            top_k=max_k,
            source=f"sample:{args.pattern}:seed={args.seed}",
            include_meta=not args.no_meta,
        )
    else:
        if args.input is None or str(args.input) == "-":
            text = sys.stdin.read()
            source = "stdin"
        else:
            text = args.input.read_text()
            source = args.input.name
        jsonl, stats = convert_text(
            text,
            fmt=args.format,
            num_layers=args.layers,
            num_experts=args.experts,
            require_complete_layers=not args.allow_incomplete,
            source=source,
            include_meta=not args.no_meta,
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(jsonl)
    else:
        sys.stdout.write(jsonl)

    stats_text = json.dumps(stats, indent=2) + "\n"
    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(stats_text)
    if args.print_stats:
        sys.stderr.write(stats_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
