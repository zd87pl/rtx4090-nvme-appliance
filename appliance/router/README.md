# Unified Tailscale LLM router (`llm-router`)

One OpenAI- and Anthropic-compatible endpoint in front of two machines:

| Node | Hardware | Engine | Role |
| --- | --- | --- | --- |
| `rtx` (`rtx.taila9f75f.ts.net`, Poland) | RTX 4090 24 GB + 128 GB RAM + 2 TB NVMe | `llama-swap` -> `llama-server` (CUDA) | `qwen3-coder-30b` daily driver, `deepseek-v4.1-flash` frontier MoE |
| `m5` (`0x7d0s-macbook-pro.taila9f75f.ts.net`, USA) | M5 Max, 128 GB unified | MLX server | fast interactive MLX models |

A request is sent to exactly one backend, so the Poland<->USA WAN round trip (~130-160 ms)
is paid once per request, never per token. The router does not split a single model
across the two machines.

`llm-router` is a single static Go binary with no dependencies outside the standard library.
It streams SSE straight through (`FlushInterval = -1`).

## Endpoints

- `GET /health`: live status of `rtx` (llama-swap) and `m5_max`, plus the alias table.
  `status` is `ok`, `partial` (local backend up, peer offline), `degraded` or `down`.
- `GET /v1/models`: merged list of rtx models, `rtx/<model>`, M5 models and `m5/<model>`
  (when the Mac is online), and the aliases.
- `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`
  (Anthropic), streaming and non-streaming.

Every routed response carries `X-LLM-Router-Backend` and `X-LLM-Router-Model`.

## Routing

| Requested `model` | Goes to |
| --- | --- |
| `qwen3-coder-30b`, `deepseek-v4.1-flash`, `rtx/<model>` | rtx llama-swap |
| `m5/<model>`, `mac/<model>`, `mlx/<model>`, or a model listed by the M5 | M5 Max (HTTP 503 with a clear message if the Mac is offline) |
| `fast`, `coder` | `qwen3-coder-30b` on rtx |
| `frontier` | `deepseek-v4.1-flash` on rtx |
| `mac`, `auto` | M5 Max default model; falls back to `qwen3-coder-30b` on rtx when the Mac is offline |

Aliases are rewritten to the real backend model name before forwarding.

## Live deployment on rtx

- `llama-swap.service` (systemd --user): `127.0.0.1:8081`, config `~/.config/llama-swap/llama-swap.rtx.yaml`
  (source: `appliance/config/live/llama-swap.rtx.yaml`).
- `llm-router.service` (systemd --user): `127.0.0.1:4000` and the Tailscale IPv4 `100.87.232.101:4000`
  (Tailscale interface only, not the LAN), config `~/.config/llm-router/router.json`.
- Both are enabled; linger is on for `saryd`, so they start after an unattended reboot.
- `tailscale serve` was left untouched (no serve config).

Unified endpoint: `http://rtx.taila9f75f.ts.net:4000/v1` (or `http://100.87.232.101:4000/v1`).

Install / reinstall on rtx (no sudo):

```bash
bash appliance/router/install-rtx.sh
```

`deepseek-v4.1-flash` is pre-configured in llama-swap with shard 1
`/models/deepseek-v4.1-flash/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf`
and the flags `--load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU -ngl 99 --moe-cache-fit -fa on -c 16384 --jinja`
plus DeepSeek sampling defaults. It only loads on the first request for `frontier`/`deepseek-v4.1-flash`,
which should happen only after `/models/deepseek-v4.1-flash/.DONE` exists.

## M5 Max local mirror

When the Mac is back on Tailscale, from a checkout of this repo on the M5 Max:

```bash
bash appliance/router/setup-m5-max.sh
```

This builds the darwin/arm64 binary (or uses `~/.local/bin/llm-router-darwin-arm64` copied from rtx),
installs `config/router.mac.json`, and loads the launchd agent `com.zd87pl.llm-router`.
On the Mac, M5/MLX models go to the local MLX server (`http://127.0.0.1:8081`, `mlx_vlm.server` serving `benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit`, by default,
override with `M5_UPSTREAM=http://127.0.0.1:<port>`), and rtx models go to
`http://rtx.taila9f75f.ts.net:4000` over Tailscale. Local endpoint: `http://127.0.0.1:4000/v1`.

If the MLX server listens on a different port, or serves the OpenAI API under another path,
adjust `m5_upstream` in `~/.config/llm-router/router.json` and restart the agent.

## Configuration

JSON file via `-config`, overridable with flags/env: `-node`/`LLM_ROUTER_NODE`,
`-listen`/`LLM_ROUTER_LISTEN` (comma-separated; `tailscale:PORT` binds the Tailscale IPv4 and
retries until it exists), `-rtx-upstream`/`LLM_ROUTER_RTX_UPSTREAM`, `-m5-upstream`/`LLM_ROUTER_M5_UPSTREAM`.
Custom `aliases` in the JSON are merged onto the defaults.

## Tests

```bash
cd appliance/router && go test ./...
```

## Peer mirroring without loops

The MLX server on the M5 Max listens on `127.0.0.1:8081` only, so rtx cannot reach it directly.
Instead, rtx's `m5_upstream` points at the M5 Max mirror router (`http://0x7d0s-macbook-pro.taila9f75f.ts.net:4000`),
which forwards to its local MLX server. To keep the two routers from looping:

- Router probes send `X-LLM-Router-Local: 1`, and a router answering that header lists only its own local backend,
  so the routers never probe each other recursively.
- Models advertised by a peer router with `owned_by` of the other side, router aliases, and `rtx/`/`m5/` prefixes are ignored.
- A request forwarded to the remote peer carries `X-LLM-Router-Hop`; if it would be forwarded across the tailnet again,
  the router returns HTTP 508 instead of bouncing it.
