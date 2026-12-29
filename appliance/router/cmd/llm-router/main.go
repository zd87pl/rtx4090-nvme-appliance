// llm-router: a tiny, dependency-free unified LLM endpoint for the RTX 4090 (llama-swap,
// CUDA) and the M5 Max (MLX) joined over Tailscale.
//
// Every request is routed to exactly one backend, so the WAN hop is paid once per
// request, never per token. The same binary runs on both machines:
//
//	--node rtx  (Poland): rtx models -> local llama-swap, m5 models -> M5 Max over Tailscale
//	--node mac  (USA):    m5 models  -> local MLX server,  rtx models -> rtx router over Tailscale
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

const version = "0.1.0"

const (
	backendRTX = "rtx"
	backendM5  = "m5"
)

// Alias maps a convenience name to a backend and model. If Fallback is set and the
// target backend is unreachable, the request goes to the fallback model on rtx.
type Alias struct {
	Backend  string `json:"backend"`
	Model    string `json:"model"`
	Fallback string `json:"fallback,omitempty"`
}

type Config struct {
	Node           string           `json:"node"`
	Listen         []string         `json:"listen"`
	RTXUpstream    string           `json:"rtx_upstream"`
	M5Upstream     string           `json:"m5_upstream"`
	M5DefaultModel string           `json:"m5_default_model"`
	FallbackModel  string           `json:"fallback_model"`
	RTXModels      []string         `json:"rtx_models"`
	Aliases        map[string]Alias `json:"aliases"`
	ProbeTimeoutMs int              `json:"probe_timeout_ms"`
	MaxBodyBytes   int64            `json:"max_body_bytes"`
	HealthCacheMs  int              `json:"health_cache_ms"`
}

func defaultConfig(node string) Config {
	c := Config{
		Node:           node,
		FallbackModel:  "qwen3-coder-30b",
		RTXModels:      []string{"qwen3-coder-30b", "deepseek-v4.1-flash"},
		ProbeTimeoutMs: 1000,
		MaxBodyBytes:   64 << 20,
		HealthCacheMs:  3000,
		Aliases: map[string]Alias{
			"fast":     {Backend: backendRTX, Model: "qwen3-coder-30b"},
			"coder":    {Backend: backendRTX, Model: "qwen3-coder-30b"},
			"frontier": {Backend: backendRTX, Model: "deepseek-v4.1-flash"},
			"mac":      {Backend: backendM5, Model: "", Fallback: "qwen3-coder-30b"},
			"auto":     {Backend: backendM5, Model: "", Fallback: "qwen3-coder-30b"},
		},
	}
	if node == "mac" {
		// On the Mac, talk to the local MLX server directly and reach rtx through its router.
		c.RTXUpstream = "http://rtx.taila9f75f.ts.net:4000"
		c.M5Upstream = "http://127.0.0.1:8080"
	} else {
		c.Node = "rtx"
		c.RTXUpstream = "http://127.0.0.1:8081"
		c.M5Upstream = "http://0x7d0s-macbook-pro.taila9f75f.ts.net:8080"
	}
	return c
}

func envOr(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

type backendStatus struct {
	URL       string   `json:"url"`
	OK        bool     `json:"ok"`
	LatencyMs int64    `json:"latency_ms"`
	Models    []string `json:"models"`
	Error     string   `json:"error,omitempty"`
}

type Router struct {
	cfg     Config
	client  *http.Client
	rtxProx *httputil.ReverseProxy
	m5Prox  *httputil.ReverseProxy

	mu       sync.Mutex
	cacheAt  time.Time
	cacheRTX backendStatus
	cacheM5  backendStatus
}

func newProxy(target *url.URL, name string) *httputil.ReverseProxy {
	return newProxyWithDialTimeout(target, name, 5*time.Second)
}

func newProxyWithDialTimeout(target *url.URL, name string, dialTimeout time.Duration) *httputil.ReverseProxy {
	p := httputil.NewSingleHostReverseProxy(target)
	orig := p.Director
	p.Director = func(r *http.Request) {
		orig(r)
		r.Host = target.Host
	}
	// Flush immediately so SSE tokens are delivered as they are produced.
	p.FlushInterval = -1
	p.Transport = &http.Transport{
		Proxy:                 nil,
		DialContext:           (&net.Dialer{Timeout: dialTimeout, KeepAlive: 30 * time.Second}).DialContext,
		MaxIdleConns:          32,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 60 * time.Minute, // frontier models can take minutes to load
		DisableCompression:    true,
	}
	p.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		log.Printf("upstream %s error: %s %s: %v", name, r.Method, r.URL.Path, err)
		writeErr(w, http.StatusBadGateway, fmt.Sprintf("%s backend (%s) unreachable: %v", name, target.Host, err), "upstream_unreachable")
	}
	return p
}

func NewRouter(cfg Config) (*Router, error) {
	rtx, err := url.Parse(cfg.RTXUpstream)
	if err != nil || rtx.Host == "" {
		return nil, fmt.Errorf("invalid rtx_upstream %q", cfg.RTXUpstream)
	}
	m5, err := url.Parse(cfg.M5Upstream)
	if err != nil || m5.Host == "" {
		return nil, fmt.Errorf("invalid m5_upstream %q", cfg.M5Upstream)
	}
	if cfg.ProbeTimeoutMs < 1000 {
		cfg.ProbeTimeoutMs = 1000
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = 64 << 20
	}
	rtxDialTimeout, m5DialTimeout := 5*time.Second, 5*time.Second
	if cfg.Node == "mac" {
		rtxDialTimeout = time.Second
	} else {
		m5DialTimeout = time.Second
	}
	return &Router{
		cfg:     cfg,
		client:  &http.Client{Timeout: time.Duration(cfg.ProbeTimeoutMs) * time.Millisecond},
		rtxProx: newProxyWithDialTimeout(rtx, backendRTX, rtxDialTimeout),
		m5Prox:  newProxyWithDialTimeout(m5, backendM5, m5DialTimeout),
	}, nil
}

func writeErr(w http.ResponseWriter, code int, msg, typ string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"type":  "error",
		"error": map[string]any{"message": msg, "type": typ, "code": code},
	})
}

func cleanErr(err error) string {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue.Err.Error()
	}
	return err.Error()
}

// probe queries /v1/models on a backend (works for llama-swap, llama-server and MLX servers).
// side is the backend being probed ("rtx" or "m5"). When that backend is itself an
// llm-router (peer mirror), its /v1/models is aggregated, so entries owned by the other
// side or router aliases are dropped. That keeps routing decisions loop-free.
func (rt *Router) probe(ctx context.Context, base, side string) backendStatus {
	st := backendStatus{URL: base, Models: []string{}}
	start := time.Now()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+"/v1/models", nil)
	// Ask a peer llm-router for its local backend only, so two routers never probe each other recursively.
	req.Header.Set(localHeader, "1")
	resp, err := rt.client.Do(req)
	st.LatencyMs = time.Since(start).Milliseconds()
	if err != nil {
		st.Error = cleanErr(err)
		return st
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode != http.StatusOK {
		st.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
		return st
	}
	var parsed struct {
		Data []struct {
			ID      string `json:"id"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		st.Error = "invalid /v1/models response"
		return st
	}
	for _, m := range parsed.Data {
		if m.ID == "" || strings.HasPrefix(m.ID, "/") {
			continue // skip local snapshot paths some MLX servers advertise
		}
		if m.OwnedBy == "llm-router-alias" {
			continue
		}
		if side == backendRTX && m.OwnedBy == "m5-max" {
			continue
		}
		if side == backendM5 && m.OwnedBy == "rtx" {
			continue
		}
		if strings.HasPrefix(m.ID, "rtx/") || strings.HasPrefix(m.ID, "m5/") {
			continue
		}
		st.Models = append(st.Models, m.ID)
	}
	st.OK = true
	return st
}

func (rt *Router) statuses(ctx context.Context) (backendStatus, backendStatus) {
	rt.mu.Lock()
	if !rt.cacheAt.IsZero() && time.Since(rt.cacheAt) < time.Duration(rt.cfg.HealthCacheMs)*time.Millisecond {
		a, b := rt.cacheRTX, rt.cacheM5
		rt.mu.Unlock()
		return a, b
	}
	rt.mu.Unlock()

	pctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Duration(rt.cfg.ProbeTimeoutMs)*time.Millisecond+time.Second)
	defer cancel()
	var a, b backendStatus
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); a = rt.probe(pctx, rt.cfg.RTXUpstream, backendRTX) }()
	go func() { defer wg.Done(); b = rt.probe(pctx, rt.cfg.M5Upstream, backendM5) }()
	wg.Wait()

	rt.mu.Lock()
	rt.cacheAt, rt.cacheRTX, rt.cacheM5 = time.Now(), a, b
	rt.mu.Unlock()
	return a, b
}

type decision struct {
	Backend string
	Model   string // model name to send upstream ("" = leave body unchanged)
	Reason  string
}

func (rt *Router) isRTXModel(name string) bool {
	return containsFold(rt.cfg.RTXModels, name)
}

func containsFold(list []string, s string) bool {
	for _, x := range list {
		if strings.EqualFold(x, s) {
			return true
		}
	}
	return false
}

// route decides where a requested model goes. m5Online is consulted only for aliases
// that allow fallback.
func (rt *Router) route(model string, rtxModels, m5Models []string, m5Online bool) decision {
	name := strings.TrimSpace(model)
	lower := strings.ToLower(name)

	if a, ok := rt.cfg.Aliases[lower]; ok {
		if a.Backend == backendM5 {
			if m5Online {
				m := a.Model
				if m == "" {
					m = rt.cfg.M5DefaultModel
				}
				if m == "" && len(m5Models) > 0 {
					m = m5Models[0]
				}
				return decision{backendM5, m, "alias " + lower + " -> m5"}
			}
			if a.Fallback != "" {
				return decision{backendRTX, a.Fallback, "alias " + lower + ": m5 offline, fallback -> rtx/" + a.Fallback}
			}
			return decision{backendM5, a.Model, "alias " + lower + " -> m5 (offline)"}
		}
		return decision{backendRTX, a.Model, "alias " + lower + " -> rtx/" + a.Model}
	}

	for _, p := range []string{"rtx/", "rtx:"} {
		if strings.HasPrefix(lower, p) {
			return decision{backendRTX, name[len(p):], "explicit rtx prefix"}
		}
	}
	for _, p := range []string{"m5/", "m5:", "mac/", "mlx/"} {
		if strings.HasPrefix(lower, p) {
			return decision{backendM5, name[len(p):], "explicit m5 prefix"}
		}
	}
	if rt.isRTXModel(name) || containsFold(rtxModels, name) {
		return decision{backendRTX, name, "rtx model"}
	}
	if containsFold(m5Models, name) {
		return decision{backendM5, name, "m5 model"}
	}
	if name == "" {
		if rt.cfg.Node == "mac" {
			return decision{backendM5, "", "no model, mac node default"}
		}
		return decision{backendRTX, "", "no model, rtx node default"}
	}
	if rt.cfg.Node == "mac" {
		return decision{backendM5, name, "unknown model, mac node default"}
	}
	return decision{backendRTX, name, "unknown model, rtx default"}
}

const hopHeader = "X-LLM-Router-Hop"
const localHeader = "X-LLM-Router-Local"

// isRemote reports whether backend is reached over Tailscale from this node.
func (rt *Router) isRemote(backend string) bool {
	if rt.cfg.Node == "mac" {
		return backend == backendRTX
	}
	return backend == backendM5
}

func (rt *Router) proxyFor(backend string) *httputil.ReverseProxy {
	if backend == backendM5 {
		return rt.m5Prox
	}
	return rt.rtxProx
}

var routedPaths = map[string]bool{
	"/v1/chat/completions": true,
	"/v1/completions":      true,
	"/v1/responses":        true,
	"/v1/messages":         true,
	"/chat/completions":    true,
	"/completions":         true,
	"/responses":           true,
	"/messages":            true,
	"/v1/embeddings":       true,
	"/completion":          true,
}

func (rt *Router) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.URL.Path == "/health" || r.URL.Path == "/healthz":
		rt.handleHealth(w, r)
		return
	case r.URL.Path == "/v1/models" || r.URL.Path == "/models":
		rt.handleModels(w, r)
		return
	case strings.HasPrefix(r.URL.Path, "/v1/models/"):
		rt.handleModelGet(w, r)
		return
	case r.URL.Path == "/":
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"service": "llm-router", "version": version, "node": rt.cfg.Node,
			"endpoints": []string{"/health", "/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"}})
		return
	}

	if r.Method == http.MethodPost && routedPaths[r.URL.Path] {
		rt.handleRouted(w, r)
		return
	}
	// Anything else (e.g. llama.cpp native /props, /slots) goes to the local node's backend.
	if rt.cfg.Node == "mac" {
		rt.m5Prox.ServeHTTP(w, r)
		return
	}
	rt.rtxProx.ServeHTTP(w, r)
}

func (rt *Router) handleRouted(w http.ResponseWriter, r *http.Request) {
	incomingHop := r.Header.Get(hopHeader)
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, rt.cfg.MaxBodyBytes))
	if err != nil {
		writeErr(w, http.StatusRequestEntityTooLarge, "request body too large or unreadable", "invalid_request_error")
		return
	}
	var payload map[string]json.RawMessage
	model := ""
	if len(bytes.TrimSpace(body)) > 0 {
		if err := json.Unmarshal(body, &payload); err != nil {
			writeErr(w, http.StatusBadRequest, "request body must be a JSON object", "invalid_request_error")
			return
		}
		if raw, ok := payload["model"]; ok {
			_ = json.Unmarshal(raw, &model)
		}
	}

	var rtxSt, m5St backendStatus
	d, rtxOnly := rt.rtxOnlyDecision(model)
	if !rtxOnly {
		rtxSt, m5St = rt.statuses(r.Context())
		d = rt.route(model, rtxSt.Models, m5St.Models, m5St.OK)
	}

	if r.Header.Get(hopHeader) != "" && rt.isRemote(d.Backend) {
		writeErr(w, http.StatusLoopDetected,
			fmt.Sprintf("routing loop prevented: model %q already crossed from the peer router and would be sent back to %s", model, d.Backend),
			"routing_loop")
		return
	}

	if d.Backend == backendM5 && !m5St.OK {
		writeErr(w, http.StatusServiceUnavailable,
			fmt.Sprintf("M5 Max backend (%s) is offline: %s. Use model 'auto' or 'mac' to fall back to rtx/%s, or an rtx model (%s).",
				rt.cfg.M5Upstream, m5St.Error, rt.cfg.FallbackModel, strings.Join(rt.cfg.RTXModels, ", ")),
			"backend_offline")
		return
	}

	if d.Model != "" && d.Model != model && payload != nil {
		enc, _ := json.Marshal(d.Model)
		payload["model"] = enc
		if nb, err := json.Marshal(payload); err == nil {
			body = nb
		}
	}

	log.Printf("%s model=%q -> %s/%s (%s)", r.URL.Path, model, d.Backend, d.Model, d.Reason)
	w.Header().Set("X-LLM-Router-Backend", d.Backend)
	if d.Model != "" {
		w.Header().Set("X-LLM-Router-Model", d.Model)
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.Header.Set("Content-Length", fmt.Sprint(len(body)))
	r.Header.Del("Accept-Encoding")
	if rt.isRemote(d.Backend) {
		r.Header.Set(hopHeader, rt.cfg.Node)
	} else {
		r.Header.Del(hopHeader)
	}
	if d.Backend == backendM5 {
		if fallback, ok := rt.m5AliasFallback(model); ok {
			rt.serveM5Alias(w, r, payload, model, fallback, incomingHop)
			return
		}
	}
	rt.proxyFor(d.Backend).ServeHTTP(w, r)
}

func (rt *Router) aliasView() map[string]string {
	out := map[string]string{}
	for k, a := range rt.cfg.Aliases {
		v := a.Backend + "/" + a.Model
		if a.Backend == backendM5 && a.Model == "" {
			v = "m5/<default>"
		}
		if a.Fallback != "" {
			v += " (fallback rtx/" + a.Fallback + ")"
		}
		out[k] = v
	}
	return out
}

func (rt *Router) handleHealth(w http.ResponseWriter, r *http.Request) {
	rtxSt, m5St := rt.statuses(r.Context())
	status := "ok"
	code := http.StatusOK
	localOK := rtxSt.OK
	if rt.cfg.Node == "mac" {
		localOK = m5St.OK
	}
	switch {
	case !rtxSt.OK && !m5St.OK:
		status = "down"
		code = http.StatusServiceUnavailable
	case !localOK:
		status = "degraded"
	case !rtxSt.OK || !m5St.OK:
		status = "partial" // local backend fine, the remote peer is offline
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":  status,
		"service": "llm-router",
		"version": version,
		"node":    rt.cfg.Node,
		"rtx":     rtxSt,
		"m5_max":  m5St,
		"aliases": rt.aliasView(),
	})
}

type modelEntry struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

func (rt *Router) modelList(ctx context.Context) []modelEntry {
	return rt.modelListScoped(ctx, false)
}

// modelListScoped lists models; localOnly skips probing the remote peer router.
func (rt *Router) modelListScoped(ctx context.Context, localOnly bool) []modelEntry {
	var rtxSt, m5St backendStatus
	if localOnly {
		pctx, cancel := context.WithTimeout(ctx, time.Duration(rt.cfg.ProbeTimeoutMs)*time.Millisecond)
		defer cancel()
		if rt.cfg.Node == "mac" {
			m5St = rt.probe(pctx, rt.cfg.M5Upstream, backendM5)
		} else {
			rtxSt = rt.probe(pctx, rt.cfg.RTXUpstream, backendRTX)
		}
	} else {
		rtxSt, m5St = rt.statuses(ctx)
	}
	now := time.Now().Unix()
	seen := map[string]bool{}
	var out []modelEntry
	add := func(id, owner string) {
		if id == "" || seen[id] {
			return
		}
		seen[id] = true
		out = append(out, modelEntry{ID: id, Object: "model", Created: now, OwnedBy: owner})
	}
	rtxModels := rtxSt.Models
	if !rtxSt.OK && len(rtxModels) == 0 && !(localOnly && rt.cfg.Node == "mac") {
		rtxModels = rt.cfg.RTXModels
	}
	for _, m := range rtxModels {
		if strings.HasPrefix(m, "rtx/") || strings.HasPrefix(m, "m5/") {
			continue // skip prefix aliases llama-swap may echo back
		}
		add(m, "rtx")
		add("rtx/"+m, "rtx")
	}
	for _, m := range m5St.Models {
		if strings.HasPrefix(m, "rtx/") || strings.HasPrefix(m, "m5/") {
			continue
		}
		add(m, "m5-max")
		add("m5/"+m, "m5-max")
	}
	aliases := make([]string, 0, len(rt.cfg.Aliases))
	for k := range rt.cfg.Aliases {
		aliases = append(aliases, k)
	}
	sort.Strings(aliases)
	for _, k := range aliases {
		add(k, "llm-router-alias")
	}
	return out
}

func (rt *Router) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	localOnly := r.Header.Get(localHeader) != ""
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": rt.modelListScoped(r.Context(), localOnly)})
}

func (rt *Router) handleModelGet(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	for _, m := range rt.modelList(r.Context()) {
		if m.ID == id {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(m)
			return
		}
	}
	writeErr(w, http.StatusNotFound, "model '"+id+"' not found", "not_found_error")
}

// tailscaleIPv4 returns the IPv4 address of the tailscale interface, if present.
func tailscaleIPv4() string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return ""
	}
	for _, ifc := range ifaces {
		if !strings.HasPrefix(ifc.Name, "tailscale") && !strings.HasPrefix(ifc.Name, "utun") {
			continue
		}
		addrs, _ := ifc.Addrs()
		for _, a := range addrs {
			var ip net.IP
			switch v := a.(type) {
			case *net.IPNet:
				ip = v.IP
			case *net.IPAddr:
				ip = v.IP
			}
			if ip4 := ip.To4(); ip4 != nil && ip4[0] == 100 && ip4[1] >= 64 && ip4[1] <= 127 {
				return ip4.String()
			}
		}
	}
	return ""
}

// expandListen resolves "tailscale:PORT" to the tailscale interface address. It returns
// "" if Tailscale has no address yet.
func expandListen(addr string) string {
	if strings.HasPrefix(addr, "tailscale:") {
		ip := tailscaleIPv4()
		if ip == "" {
			return ""
		}
		return net.JoinHostPort(ip, strings.TrimPrefix(addr, "tailscale:"))
	}
	return addr
}

func loadConfig(path, node string) (Config, error) {
	cfg := defaultConfig(node)
	if path == "" {
		return cfg, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return cfg, err
	}
	// Decode node first so node-specific defaults apply before overrides.
	var head struct {
		Node string `json:"node"`
	}
	if err := json.Unmarshal(b, &head); err != nil {
		return cfg, err
	}
	if node == "" && head.Node != "" {
		node = head.Node
	}
	cfg = defaultConfig(node)
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return cfg, err
	}
	if al, ok := raw["aliases"]; ok {
		// Merge aliases onto defaults instead of replacing them.
		var m map[string]Alias
		if err := json.Unmarshal(al, &m); err != nil {
			return cfg, err
		}
		for k, v := range m {
			cfg.Aliases[strings.ToLower(k)] = v
		}
		delete(raw, "aliases")
	}
	rest, _ := json.Marshal(raw)
	if err := json.Unmarshal(rest, &cfg); err != nil {
		return cfg, err
	}
	if node != "" {
		cfg.Node = node
	}
	return cfg, nil
}

func main() {
	var (
		configPath = flag.String("config", envOr("LLM_ROUTER_CONFIG", ""), "optional JSON config file")
		node       = flag.String("node", envOr("LLM_ROUTER_NODE", ""), "node role: rtx or mac (default from config, else rtx)")
		listen     = flag.String("listen", envOr("LLM_ROUTER_LISTEN", ""), "comma-separated listen addresses; 'tailscale:PORT' binds the tailscale IPv4 only")
		rtxUp      = flag.String("rtx-upstream", envOr("LLM_ROUTER_RTX_UPSTREAM", ""), "rtx backend base URL")
		m5Up       = flag.String("m5-upstream", envOr("LLM_ROUTER_M5_UPSTREAM", ""), "M5 Max backend base URL")
		showVer    = flag.Bool("version", false, "print version and exit")
	)
	flag.Parse()
	if *showVer {
		fmt.Println("llm-router", version)
		return
	}
	cfg, err := loadConfig(*configPath, *node)
	if err != nil {
		log.Fatalf("config: %v", err)
	}
	if *rtxUp != "" {
		cfg.RTXUpstream = *rtxUp
	}
	if *m5Up != "" {
		cfg.M5Upstream = *m5Up
	}
	if *listen != "" {
		cfg.Listen = strings.Split(*listen, ",")
	}
	if len(cfg.Listen) == 0 {
		cfg.Listen = []string{"127.0.0.1:4000", "tailscale:4000"}
	}
	rt, err := NewRouter(cfg)
	if err != nil {
		log.Fatal(err)
	}

	srv := &http.Server{
		Handler:           rt,
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	log.Printf("llm-router %s node=%s rtx=%s m5=%s", version, cfg.Node, cfg.RTXUpstream, cfg.M5Upstream)

	var wg sync.WaitGroup
	for _, l := range cfg.Listen {
		l = strings.TrimSpace(l)
		if l == "" {
			continue
		}
		wg.Add(1)
		go func(spec string) {
			defer wg.Done()
			for {
				addr := expandListen(spec)
				if addr == "" {
					log.Printf("listen %s: tailscale address not available yet, retrying in 5s", spec)
					time.Sleep(5 * time.Second)
					continue
				}
				ln, err := net.Listen("tcp", addr)
				if err != nil {
					log.Printf("listen %s (%s): %v; retrying in 5s", spec, addr, err)
					time.Sleep(5 * time.Second)
					continue
				}
				log.Printf("listening on http://%s", addr)
				if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
					log.Printf("serve %s: %v", addr, err)
				}
				return
			}
		}(l)
	}

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	<-sig
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}
