# Antigravity Helium XHigh Prompt

Model: `gemini-helium-xhigh` (`--effort xhigh --mode auto`)

## Turn 1 (`/plan`)
/plan Read GOAL.md carefully and design the complete architecture, directory layout, language choice for engine/ (check what toolchains are installed on this M5 like cargo/rustc, clang++/cmake, python3), module interfaces, and verification plan. Write the detailed plan to PLAN.md.

## Turn 2 (`/goal /swarm`)
/goal /swarm Execute PLAN.md to build the entire repository described in GOAL.md. Coordinate specialized swarm agents in parallel: (1) @appliance-eng for appliance/ Omarchy scripts, systemd units, llama-swap config, Tailscale setup, telemetry service, and benchmark harness; (2) @engine-eng for engine/ expert-major .emoe storage format + packer CLI, async O_DIRECT/io_uring + POSIX I/O & double-buffered staging ring, adaptive 3-tier VRAM/RAM/NVMe cache, lookahead prefetcher, cache-aware speculative decoder, and CUDA sm_89 backend; (3) @docs-bench for root README.md, day-one deployment runbook, and end-to-end simulation demo; (4) @verifier to run all unit/integration tests, bash -n / shellcheck, and verify every deliverable in GOAL.md. Keep iterating until every check passes cleanly on this M5 machine, then git add, commit with clear commit message(s), and git push to origin main.
