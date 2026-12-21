# Program

Task id: rtx4090-emoe-ratchet

## Objective

Maximize the composite 3-tier MoE engine throughput score (`METRIC`, geometric mean of decode tok/s and cache-aware speculative decode tok/s across `zipf-markov`, `phase-shift`, and `uniform-adversarial` workloads at 512 tokens, seed 42) without modifying the hardware physics model, workload generators, or benchmark harness.

## Scope

### Editable

- `engine/crates/emoe-cache/src/**`
- `engine/crates/emoe-prefetch/src/**`
- `engine/crates/emoe-speculative/src/**`
- `engine/crates/emoe-format/src/**`
- `engine/crates/emoe-io/src/**`

### Protected

- `program.md`
- `checks.sh`
- `tools/**`
- `engine/crates/emoe-sim/**`
- `engine/crates/emoe-cli/**`
- `engine/cuda/**`
- `engine/crates/emoe-cuda-ffi/**`
- `appliance/**`
