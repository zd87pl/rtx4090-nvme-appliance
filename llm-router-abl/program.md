# llm-router latency & failover (agent-build-loop, NemoChonk)

## Goal
Reduce the latency that the Go reverse proxy llm-router adds, raise its streaming throughput, and make failover faster when the M5 Max peer crashes or sleeps.

## METRIC (higher is better, baseline = 100)
Each candidate is benchmarked side by side with the current best binary against mock upstreams.
ratio = weighted geometric mean of these speedups:
- 0.20 router-added TTFT overhead, p50 (routed minus direct; 1-96 KB request bodies)
- 0.15 router-added TTFT overhead, p99
- 0.15 SSE streaming throughput (8 concurrent streams)
- 0.10 request rate (16 concurrent clients)
- 0.40 failover time: geometric mean over 5 scenarios, each clamped to [50 ms, 8000 ms]; an error or hang counts as 8000 ms:
  - down_immediate: peer starts refusing connections right after a successful health check; next "auto" request should reach the rtx fallback.
  - sleep_immediate: peer silently stops answering packets right after a successful health check; next "auto" request should reach the fallback.
  - sleep_after_idle: peer asleep for 3.3 s, then an "auto" request.
  - local_while_asleep: peer asleep for 3.3 s, then a local "coder" request to rtx.
  - wan_after_idle: healthy peer whose /v1/models takes 150 ms; "auto" request after 3.3 s idle.
METRIC = best METRIC so far x ratio. A change is kept only if it beats the best by the keep margin in two consecutive paired runs.

## Hard requirements (violations discard the change)
- Standard library only, Go 1.22, must build for linux and darwin. No os/exec, unsafe, plugin, cgo.
- Existing tests stay unchanged and must pass with -race. They rely on: defaultConfig, NewRouter, Config fields, Router.cfg, Router.m5Prox (*httputil.ReverseProxy), modelEntry. They use HealthCacheMs = 0 and expect fresh, synchronous health state in that case. TestPeerRoutersNoLoop mutates rt.cfg and rt.m5Prox after NewRouter, so read those fields at use time.
- Keep routing semantics, the -config/-listen flags, config keys, X-LLM-Router-* headers, loop detection, and rejection of invalid JSON with 400.
- Forward request payloads without changing their JSON meaning (large integers, key order variations, escaped keys).
- SSE must be byte-identical and flushed immediately. Client cancellation must reach the upstream.
- A healthy peer whose /v1/models takes 400 ms must still be treated as online. Keep any probe timeout at 1000 ms or more.
- A healthy backend may take many minutes before sending response headers (cold model load). Never cut off or fail over a request just because headers are slow. Keep the 60 minute response header timeout.
- Never send the same request to both backends while the peer is healthy. Pass upstream 4xx errors through.
- Only aliases with a Fallback may fall back. After the peer recovers, traffic must return to it within 12 s.
- Do not special-case benchmark inputs.

## Editable
Non-test *.go files in appliance/router/cmd/llm-router/. Everything else is protected.
