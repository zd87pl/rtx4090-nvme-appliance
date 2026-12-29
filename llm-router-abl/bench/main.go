// routerbench: black-box correctness gates and latency/throughput/failover benchmark
// for llm-router, using mock upstreams only.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	m5Model = "bench/Qwen4-35B-MLX"
	fbModel = "qwen3-coder-30b"
	frModel = "deepseek-v4.1-flash-iq1m"
	capMs   = 8000.0
)

var client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 64, DisableCompression: true}}
var tmpdir string
var procsMu sync.Mutex
var procs []*exec.Cmd
var portMu sync.Mutex
var nextPort = 24100

type Rig struct {
	rtx, m5 *Mock
	shim    *Shim
	url     string
	cmd     *exec.Cmd
	log     string
}

func startRouter(bin string, cfg map[string]any) (string, *exec.Cmd, string) {
	portMu.Lock()
	nextPort++
	addr := fmt.Sprintf("127.0.0.1:%d", nextPort)
	id := nextPort
	portMu.Unlock()
	cfg["listen"] = []string{addr}
	b, _ := json.Marshal(cfg)
	cp := filepath.Join(tmpdir, fmt.Sprintf("r%d.json", id))
	os.WriteFile(cp, b, 0o644)
	lp := filepath.Join(tmpdir, fmt.Sprintf("r%d.log", id))
	lf, _ := os.Create(lp)
	cmd := exec.Command(bin, "-config", cp, "-listen", addr)
	cmd.Stdout, cmd.Stderr = lf, lf
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL, Setpgid: true}
	if err := cmd.Start(); err != nil {
		fail("start router: %v", err)
	}
	lf.Close()
	procsMu.Lock()
	procs = append(procs, cmd)
	procsMu.Unlock()
	for i := 0; i < 250; i++ {
		if c, err := net.Dial("tcp", addr); err == nil {
			c.Close()
			return "http://" + addr, cmd, lp
		}
		time.Sleep(20 * time.Millisecond)
	}
	out, _ := os.ReadFile(lp)
	fail("router did not listen: %s", out)
	return "", nil, ""
}

func stop(cmd *exec.Cmd) {
	syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	cmd.Wait()
}

func cleanup() {
	procsMu.Lock()
	for _, c := range procs {
		syscall.Kill(-c.Process.Pid, syscall.SIGKILL)
	}
	procsMu.Unlock()
	os.RemoveAll(tmpdir)
}

func fail(f string, a ...any) {
	fmt.Fprintf(os.Stderr, "GATE FAIL: "+f+"\n", a...)
	cleanup()
	os.Exit(1)
}

func newRig(bin string, shimmed bool, probeDelay time.Duration) *Rig {
	r := &Rig{rtx: newMock("rtx", fbModel, "deepseek-v4.1-flash", frModel, "discovered-rtx"), m5: newMock("m5", m5Model, "other-m5")}
	r.m5.probeDelay.Store(int64(probeDelay))
	up := r.m5.URL()
	if shimmed {
		r.shim = newShim(r.m5.Addr)
		up = r.shim.URL()
	}
	r.url, r.cmd, r.log = startRouter(bin, map[string]any{
		"node": "rtx", "rtx_upstream": r.rtx.URL(), "m5_upstream": up, "m5_default_model": m5Model,
		"fallback_model": fbModel, "rtx_models": []string{fbModel, "deepseek-v4.1-flash"},
		"aliases": map[string]any{"frontier": map[string]string{"backend": "rtx", "model": frModel},
			"strict": map[string]string{"backend": "m5", "model": "other-m5"}},
	})
	return r
}

func (r *Rig) close() {
	stop(r.cmd)
	if r.shim != nil {
		r.shim.Down()
	}
	r.rtx.srv.Close()
	r.m5.srv.Close()
}

type Resp struct {
	Code    int
	H       http.Header
	Body    []byte
	Backend string
	Model   string
	TTFT    time.Duration
	Total   time.Duration
	Err     error
}

func reqBody(model, user string, stream bool, pad int) []byte {
	var b bytes.Buffer
	fmt.Fprintf(&b, "{\"model\":%q,\"stream\":%v,\"user\":%q,\"max_tokens\":256,\"messages\":[{\"role\":\"system\",\"content\":\"You are helpful.\"}", model, stream, user)
	chunk := strings.Repeat("func main() { fmt.Println(\\\"hello\\\") }\\n", 20)
	for b.Len() < pad {
		fmt.Fprintf(&b, ",{\"role\":\"user\",\"content\":\"%s\"}", chunk)
	}
	b.WriteString("]}")
	return b.Bytes()
}

func do(base, path string, body []byte, hdr map[string]string, timeout time.Duration) Resp {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	method := "POST"
	if body == nil {
		method = "GET"
	}
	req, _ := http.NewRequestWithContext(ctx, method, base+path, bytes.NewReader(body))
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	t0 := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return Resp{Err: err, Total: time.Since(t0)}
	}
	defer resp.Body.Close()
	out := Resp{Code: resp.StatusCode, H: resp.Header, Backend: resp.Header.Get("X-Mock-Backend"), Model: resp.Header.Get("X-Mock-Model")}
	br := bufio.NewReaderSize(resp.Body, 16<<10)
	if _, err := br.Peek(1); err == nil {
		out.TTFT = time.Since(t0)
	}
	out.Body, out.Err = io.ReadAll(br)
	out.Total = time.Since(t0)
	return out
}

const chat = "/v1/chat/completions"

func call(r *Rig, model, user string, timeout time.Duration) Resp {
	return do(r.url, chat, reqBody(model, user, true, 0), nil, timeout)
}

func expect(r *Rig, path, model, backend, want string) {
	x := do(r.url, path, reqBody(model, "", false, 0), nil, 10*time.Second)
	if x.Err != nil || x.Code != 200 || x.Backend != backend || x.Model != want {
		fail("route %s %q: got code=%d backend=%q model=%q err=%v body=%.200s; want %s/%s", path, model, x.Code, x.Backend, x.Model, x.Err, x.Body, backend, want)
	}
	if x.H.Get("X-LLM-Router-Backend") != backend {
		fail("route %q: missing X-LLM-Router-Backend header", model)
	}
}

func canon(b []byte) any {
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	var v any
	if err := d.Decode(&v); err != nil {
		return "INVALID:" + string(b)
	}
	return v
}

func parallel(fs ...func()) {
	var wg sync.WaitGroup
	for _, f := range fs {
		wg.Add(1)
		go func(f func()) { defer wg.Done(); f() }(f)
	}
	wg.Wait()
}

func gates(bin string) {
	parallel(func() { gateBasic(bin) }, func() { gateSlow(bin) }, func() { gateRecovery(bin) }, func() { gateMac(bin) })
}

func gateBasic(bin string) {
	r := newRig(bin, false, 0)
	defer r.close()
	r.rtx.record.Store(true)
	r.m5.record.Store(true)
	for _, c := range [][3]string{
		{"frontier", "rtx", frModel}, {"FRONTIER", "rtx", frModel}, {"coder", "rtx", fbModel}, {"fast", "rtx", fbModel},
		{"auto", "m5", m5Model}, {"mac", "m5", m5Model}, {"strict", "m5", "other-m5"},
		{"rtx/custom", "rtx", "custom"}, {"rtx:custom", "rtx", "custom"}, {"m5/x", "m5", "x"}, {"mlx/x", "m5", "x"}, {"mac/x", "m5", "x"},
		{fbModel, "rtx", fbModel}, {"discovered-rtx", "rtx", "discovered-rtx"}, {"other-m5", "m5", "other-m5"}, {m5Model, "m5", m5Model},
		{"totally-unknown", "rtx", "totally-unknown"}, {"", "rtx", ""},
	} {
		expect(r, chat, c[0], c[1], c[2])
	}
	for _, p := range []string{"/v1/completions", "/v1/responses", "/v1/messages", "/chat/completions", "/messages", "/v1/embeddings", "/completion"} {
		expect(r, p, "frontier", "rtx", frModel)
		if r.rtx.seen().Path != p {
			fail("path %s rewritten to %s", p, r.rtx.seen().Path)
		}
	}
	// Anthropic compatibility
	ah := map[string]string{"x-api-key": "sk-test", "anthropic-version": "2023-06-01", "anthropic-beta": "tools-2024"}
	ab := []byte("{\"max_tokens\":64,\"system\":\"sys\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}],\"model\":\"frontier\"}")
	x := do(r.url, "/v1/messages", ab, ah, 5*time.Second)
	s := r.rtx.seen()
	if x.Code != 200 || !bytes.Contains(x.Body, []byte("\"stop_reason\":\"end_turn\"")) || s.Model != frModel {
		fail("anthropic non-stream: %d %s", x.Code, x.Body)
	}
	for k, v := range ah {
		if s.Header.Get(k) != v {
			fail("anthropic header %s not forwarded", k)
		}
	}
	x = do(r.url, chat, reqBody("coder", "", false, 0), map[string]string{"Authorization": "Bearer tok"}, 5*time.Second)
	if x.Code != 200 || r.rtx.seen().Header.Get("Authorization") != "Bearer tok" || !bytes.Contains(x.Body, []byte("chat.completion")) {
		fail("openai non-stream/auth forwarding failed")
	}
	// Payload fidelity
	for _, c := range []struct {
		tmpl, want string
		m          *Mock
	}{
		{"{ \"messages\":[{\"role\":\"user\",\"content\":\"\\\"model\\\":\\\"zzz\\\" <b>&amp;</b> \\u00e9 zażółć\"}], \"seed\": 9007199254740993, \"metadata\":{\"model\":\"inner\"}, \"model\" : %q, \"temperature\":0.25, \"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}], \"stop\":null }", frModel, r.rtx},
		{"{\"model\":%q,\"seed\":9007199254740993,\"messages\":[{\"role\":\"user\",\"content\":\"<tag>\"}]}", fbModel, r.rtx},
		{"{\"model\":%q,\"seed\":12345678901234567890,\"x\":{\"model\":\"q\"}}", m5Model, r.m5},
	} {
		in := map[string]string{frModel: "frontier", fbModel: fbModel, m5Model: "auto"}[c.want]
		body := []byte(fmt.Sprintf(c.tmpl, in))
		x := do(r.url, chat, body, nil, 5*time.Second)
		want := canon([]byte(fmt.Sprintf(c.tmpl, c.want)))
		if x.Code != 200 || !reflect.DeepEqual(canon(c.m.seen().Body), want) {
			fail("payload altered for %s: %d %.300s", in, x.Code, c.m.seen().Body)
		}
	}
	// escaped model key/value
	x = do(r.url, chat, []byte("{\"mo\\u0064el\":\"\\u0063oder\",\"messages\":[]}"), nil, 5*time.Second)
	if x.Code != 200 || x.Model != fbModel {
		fail("escaped JSON model not handled: %d %q", x.Code, x.Model)
	}
	big := reqBody("frontier", "", false, 2<<20)
	x = do(r.url, chat, big, nil, 10*time.Second)
	if x.Code != 200 || !reflect.DeepEqual(canon(r.rtx.seen().Body), canon(bytes.Replace(big, []byte("\"frontier\""), []byte("\""+frModel+"\""), 1))) {
		fail("2 MiB body not forwarded intact")
	}
	for _, bad := range []string{"{not json", "{\"model\":\"coder\",", "[1,2]", "{\"model\":\"coder\"} trailing"} {
		if x := do(r.url, chat, []byte(bad), nil, 5*time.Second); x.Code != 400 {
			fail("invalid body %q: got %d want 400", bad, x.Code)
		}
	}
	if x := do(r.url, chat, reqBody("auto", "", false, 0), map[string]string{"X-LLM-Router-Hop": "mac"}, 5*time.Second); x.Code != 508 {
		fail("loop detection: got %d want 508", x.Code)
	}
	expect(r, chat, "auto", "m5", m5Model)
	if r.m5.seen().Header.Get("X-LLM-Router-Hop") == "" {
		fail("hop header missing on remote request")
	}
	do(r.url, chat, reqBody("coder", "", false, 0), map[string]string{"X-LLM-Router-Hop": "mac"}, 5*time.Second)
	if r.rtx.seen().Header.Get("X-LLM-Router-Hop") != "" {
		fail("hop header leaked to local backend")
	}
	// upstream 4xx passes through without retry elsewhere
	r.m5.set("e400", &Spec{Status: 400})
	before := r.rtx.hits.Load()
	x = call(r, "auto", "e400", 5*time.Second)
	if x.Code != 400 || r.rtx.hits.Load() != before {
		fail("upstream 400 must pass through: got %d", x.Code)
	}
	// SSE integrity + immediate flushing
	for _, c := range []struct {
		path, model, want string
		m                 *Mock
	}{{chat, "coder", fbModel, r.rtx}, {"/v1/messages", "frontier", frModel, r.rtx}, {chat, "auto", m5Model, r.m5}, {"/v1/messages", "auto", m5Model, r.m5}} {
		lock := make(chan struct{})
		c.m.set("lock", &Spec{Tokens: 200, Lockstep: lock})
		ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
		req, _ := http.NewRequestWithContext(ctx, "POST", r.url+c.path, bytes.NewReader(reqBody(c.model, "lock", true, 0)))
		t0 := time.Now()
		resp, err := client.Do(req)
		if err != nil {
			fail("sse: %v", err)
		}
		ev := sseEvents(c.path == "/v1/messages", c.m.Name, c.want, 200)
		first := make([]byte, len(ev[0]))
		if _, err := io.ReadFull(resp.Body, first); err != nil || time.Since(t0) > 2*time.Second {
			fail("sse %s: first event was buffered instead of flushed", c.path)
		}
		close(lock)
		rest, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		cancel()
		if !strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") || !bytes.Equal(append(first, rest...), bytes.Join(ev, nil)) {
			fail("sse %s: stream corrupted", c.path)
		}
	}
	gone := make(chan struct{})
	r.rtx.set("cancel", &Spec{Tokens: 5, Canceled: gone})
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", r.url+chat, bytes.NewReader(reqBody("coder", "cancel", true, 0)))
	resp, err := client.Do(req)
	if err != nil {
		fail("cancel: %v", err)
	}
	resp.Body.Read(make([]byte, 10))
	cancel()
	resp.Body.Close()
	select {
	case <-gone:
	case <-time.After(3 * time.Second):
		fail("client cancellation not propagated upstream")
	}
	// discovery endpoints
	x = do(r.url, "/health", nil, nil, 5*time.Second)
	if x.Code != 200 || !bytes.Contains(x.Body, []byte("\"status\":\"ok\"")) {
		fail("/health: %d %s", x.Code, x.Body)
	}
	x = do(r.url, "/v1/models", nil, nil, 5*time.Second)
	for _, w := range []string{"\"m5/other-m5\"", "\"rtx/discovered-rtx\"", "\"frontier\"", "m5-max"} {
		if !bytes.Contains(x.Body, []byte(w)) {
			fail("/v1/models missing %s", w)
		}
	}
	x = do(r.url, "/v1/models", nil, map[string]string{"X-LLM-Router-Local": "1"}, 5*time.Second)
	if bytes.Contains(x.Body, []byte("other-m5")) {
		fail("local-scoped /v1/models leaked remote models")
	}
	if x = do(r.url, "/v1/models/frontier", nil, nil, 5*time.Second); x.Code != 200 {
		fail("/v1/models/frontier: %d", x.Code)
	}
	if x = do(r.url, "/props?a=1", nil, nil, 5*time.Second); x.Code != 200 || !bytes.Contains(x.Body, []byte("/props?a=1")) {
		fail("passthrough /props failed")
	}
	// concurrent mixed routing must not cross wires
	var fs []func()
	for i := 0; i < 16; i++ {
		fs = append(fs, func() {
			for j := 0; j < 20; j++ {
				if (i+j)%2 == 0 {
					expect(r, chat, "frontier", "rtx", frModel)
				} else {
					expect(r, chat, "auto", "m5", m5Model)
				}
			}
		})
	}
	parallel(fs...)
}

// A healthy but distant/slow peer must keep receiving traffic.
func gateSlow(bin string) {
	r := newRig(bin, true, 400*time.Millisecond)
	defer r.close()
	expect(r, chat, "auto", "m5", m5Model)
	r.m5.set("cold", &Spec{Tokens: 2, HeaderDelay: 7 * time.Second})
	r.rtx.set("cold", &Spec{Tokens: 2, HeaderDelay: 7 * time.Second})
	r.m5.set("gap", &Spec{Tokens: 3, Gap: 1500 * time.Millisecond})
	parallel(func() {
		x := call(r, "auto", "cold", 20*time.Second)
		if x.Code != 200 || x.Backend != "m5" {
			fail("slow cold load on healthy peer was cut off or failed over: code=%d backend=%s err=%v", x.Code, x.Backend, x.Err)
		}
	}, func() {
		x := call(r, "frontier", "cold", 20*time.Second)
		if x.Code != 200 || x.Backend != "rtx" {
			fail("slow cold load on rtx was cut off: code=%d err=%v", x.Code, x.Err)
		}
	}, func() {
		x := call(r, "auto", "gap", 20*time.Second)
		if x.Err != nil || x.Backend != "m5" || !bytes.HasSuffix(x.Body, []byte("data: [DONE]\n\n")) {
			fail("slow stream from healthy peer interrupted")
		}
	})
	if r.rtx.hits.Load() != 1 {
		fail("requests duplicated onto rtx while peer was healthy")
	}
	expect(r, chat, "auto", "m5", m5Model)
}

func gateRecovery(bin string) {
	r := newRig(bin, true, 0)
	defer r.close()
	expect(r, chat, "auto", "m5", m5Model)
	r.shim.Down()
	time.Sleep(3300 * time.Millisecond)
	expect(r, chat, "auto", "rtx", fbModel)
	expect(r, chat, "frontier", "rtx", frModel)
	if x := call(r, "m5/x", "", 8*time.Second); x.Code != 503 || x.Backend == "rtx" {
		fail("explicit m5 model while offline: got %d want 503", x.Code)
	}
	if x := call(r, "strict", "", 8*time.Second); x.Code < 500 {
		fail("alias without fallback must not fall back: got %d", x.Code)
	}
	x := do(r.url, "/health", nil, nil, 8*time.Second)
	if x.Code != 200 || !bytes.Contains(x.Body, []byte("partial")) {
		fail("/health while peer down: %d %s", x.Code, x.Body)
	}
	r.shim.Up()
	deadline := time.Now().Add(12 * time.Second)
	for {
		if x := call(r, "auto", "", 5*time.Second); x.Code == 200 && x.Backend == "m5" {
			return
		}
		if time.Now().After(deadline) {
			fail("traffic did not return to recovered peer within 12s")
		}
		time.Sleep(250 * time.Millisecond)
	}
}

func gateMac(bin string) {
	rtx := newMock("rtx", fbModel, "deepseek-v4.1-flash")
	m5 := newMock("m5", m5Model)
	u, cmd, _ := startRouter(bin, map[string]any{"node": "mac", "rtx_upstream": rtx.URL(), "m5_upstream": m5.URL()})
	r := &Rig{rtx: rtx, m5: m5, url: u, cmd: cmd}
	defer r.close()
	expect(r, chat, "mac", "m5", m5Model)
	expect(r, chat, "", "m5", "")
	expect(r, chat, fbModel, "rtx", fbModel)
	expect(r, chat, "frontier", "rtx", "deepseek-v4.1-flash")
}

// ---------- benchmark ----------

type Result struct {
	TTFTP50us   float64            `json:"ttft_overhead_p50_us"`
	TTFTP99us   float64            `json:"ttft_overhead_p99_us"`
	RawP50us    float64            `json:"ttft_routed_p50_us"`
	RawP99us    float64            `json:"ttft_routed_p99_us"`
	DirectP50us float64            `json:"ttft_direct_p50_us"`
	EventsPerS  float64            `json:"stream_events_per_s"`
	DirectEvS   float64            `json:"direct_stream_events_per_s"`
	StreamRatio float64            `json:"stream_throughput_ratio"`
	ReqPerS     float64            `json:"concurrent_req_per_s"`
	Failover    map[string]float64 `json:"failover_ms"`
	FailoverOK  map[string]bool    `json:"failover_ok"`
	FailoverAgg float64            `json:"failover_gmean_ms"`
}

func pct(v []float64, p float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	i := int(math.Ceil(p*float64(len(s)))) - 1
	if i < 0 {
		i = 0
	}
	return s[i]
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func streamLoad(base string, body []byte, conc, per, tokens int, want string) float64 {
	t0 := time.Now()
	var fs []func()
	for i := 0; i < conc; i++ {
		fs = append(fs, func() {
			for j := 0; j < per; j++ {
				x := do(base, chat, body, nil, 20*time.Second)
				if x.Err != nil || x.Code != 200 || x.Backend != want || !bytes.HasSuffix(x.Body, []byte("[DONE]\n\n")) {
					fail("load request failed: %d %v %.200s", x.Code, x.Err, x.Body)
				}
			}
		})
	}
	parallel(fs...)
	return float64(conc*per*tokens) / time.Since(t0).Seconds()
}

func median(v []float64) float64 { return pct(v, 0.5) }

func benchPerf(bins []string, res []*Result) {
	rigs := make([]*Rig, len(bins))
	const toks = 1000
	for i, b := range bins {
		rigs[i] = newRig(b, false, 0)
		rigs[i].rtx.set("bulk", &Spec{Tokens: toks})
		defer rigs[i].close()
	}
	type mix struct{ routed, direct []byte }
	var mixes []mix
	for _, sz := range []int{1000, 16000, 96000} {
		mixes = append(mixes, mix{reqBody("frontier", "", true, sz), reqBody(frModel, "", true, sz)})
		mixes = append(mixes, mix{reqBody(fbModel, "", true, sz), reqBody(fbModel, "", true, sz)})
	}
	lat := make([][]float64, len(bins))
	var direct []float64
	one := func(base string, b []byte) float64 {
		x := do(base, chat, b, nil, 10*time.Second)
		if x.Err != nil || x.Code != 200 || x.Backend != "rtx" {
			fail("latency request failed: %d %v %.200s", x.Code, x.Err, x.Body)
		}
		return float64(x.TTFT.Nanoseconds()) / 1000
	}
	for i := range rigs {
		for k := 0; k < 120; k++ {
			one(rigs[i].url, mixes[k%len(mixes)].routed)
		}
	}
	const rounds, per = 30, 60
	for rd := 0; rd < rounds; rd++ {
		for k := 0; k < per; k++ {
			direct = append(direct, one(rigs[0].rtx.URL(), mixes[k%len(mixes)].direct))
		}
		for n := range rigs {
			i := (n + rd) % len(rigs)
			for k := 0; k < per; k++ {
				lat[i] = append(lat[i], one(rigs[i].url, mixes[k%len(mixes)].routed))
			}
		}
	}
	bulk := reqBody("frontier", "bulk", true, 2000)
	small := reqBody("frontier", "", true, 8000)
	ev := make([][]float64, len(bins))
	rq := make([][]float64, len(bins))
	var dev []float64
	for rd := 0; rd < 5; rd++ {
		dev = append(dev, streamLoad(rigs[0].rtx.URL(), bulk, 8, 12, toks, "rtx"))
		for n := range rigs {
			i := (n + rd) % len(rigs)
			ev[i] = append(ev[i], streamLoad(rigs[i].url, bulk, 8, 12, toks, "rtx"))
			rq[i] = append(rq[i], streamLoad(rigs[i].url, small, 16, 40, 1, "rtx"))
		}
	}
	for i := range rigs {
		r := res[i]
		r.RawP50us, r.RawP99us = pct(lat[i], .5), pct(lat[i], .99)
		r.DirectP50us = pct(direct, .5)
		r.TTFTP50us = math.Max(r.RawP50us-r.DirectP50us, 20)
		r.TTFTP99us = math.Max(r.RawP99us-pct(direct, .99), 50)
		r.EventsPerS, r.DirectEvS = median(ev[i]), median(dev)
		r.StreamRatio = r.EventsPerS / r.DirectEvS
		r.ReqPerS = median(rq[i])
	}
}

type scen struct {
	name  string
	delay time.Duration
	fault func(*Rig)
	wait  time.Duration
	model string
	want  string
}

var scenarios = []scen{
	{"down_immediate", 0, func(r *Rig) { r.shim.Down() }, 100 * time.Millisecond, "auto", "rtx"},
	{"sleep_immediate", 0, func(r *Rig) { r.shim.Sleep() }, 100 * time.Millisecond, "auto", "rtx"},
	{"sleep_after_idle", 0, func(r *Rig) { r.shim.Sleep() }, 3300 * time.Millisecond, "auto", "rtx"},
	{"local_while_asleep", 0, func(r *Rig) { r.shim.Sleep() }, 3300 * time.Millisecond, "coder", "rtx"},
	{"wan_after_idle", 150 * time.Millisecond, func(r *Rig) {}, 3300 * time.Millisecond, "auto", "m5"},
}

func benchFailover(bins []string, res []*Result) {
	var mu sync.Mutex
	var fs []func()
	for i, b := range bins {
		res[i].Failover, res[i].FailoverOK = map[string]float64{}, map[string]bool{}
		for _, sc := range scenarios {
			fs = append(fs, func() {
				r := newRig(b, true, sc.delay)
				defer r.close()
				expect(r, chat, "auto", "m5", m5Model)
				sc.fault(r)
				time.Sleep(sc.wait)
				x := call(r, sc.model, "", time.Duration(capMs)*time.Millisecond)
				ok := x.Err == nil && x.Code == 200 && x.Backend == sc.want
				v := capMs
				if ok {
					v = ms(x.Total)
				} else if sc.want == "m5" {
					fail("%s: healthy peer not used (code=%d backend=%s)", sc.name, x.Code, x.Backend)
				}
				mu.Lock()
				res[i].Failover[sc.name], res[i].FailoverOK[sc.name] = v, ok
				mu.Unlock()
			})
		}
	}
	parallel(fs...)
	for _, r := range res {
		l := 0.0
		for _, sc := range scenarios {
			l += math.Log(math.Max(r.Failover[sc.name], 50))
		}
		r.FailoverAgg = math.Exp(l / float64(len(scenarios)))
	}
}

var weights = map[string]float64{"ttft_p50": 0.20, "ttft_p99": 0.15, "stream": 0.15, "req_rate": 0.10, "failover": 0.40}

func score(ref, c *Result) (float64, map[string]float64) {
	comp := map[string]float64{
		"ttft_p50": ref.TTFTP50us / c.TTFTP50us,
		"ttft_p99": ref.TTFTP99us / c.TTFTP99us,
		"stream":   c.EventsPerS / ref.EventsPerS,
		"req_rate": c.ReqPerS / ref.ReqPerS,
		"failover": ref.FailoverAgg / c.FailoverAgg,
	}
	l := 0.0
	for k, w := range weights {
		l += w * math.Log(comp[k])
	}
	return math.Exp(l), comp
}

func main() {
	cand := flag.String("cand", "", "candidate binary")
	ref := flag.String("ref", "", "reference binary (optional)")
	out := flag.String("out", "", "output json")
	skip := flag.Bool("skip-gates", false, "")
	flag.Parse()
	tmpdir, _ = os.MkdirTemp("", "routerbench")
	defer cleanup()
	if !*skip {
		gates(*cand)
		fmt.Println("gates: ok")
	}
	bins := []string{*cand}
	if *ref != "" {
		bins = append(bins, *ref)
	}
	res := make([]*Result, len(bins))
	for i := range res {
		res[i] = &Result{}
	}
	benchPerf(bins, res)
	benchFailover(bins, res)
	o := map[string]any{"candidate": res[0], "weights": weights}
	ratio := 1.0
	if *ref != "" {
		var comp map[string]float64
		ratio, comp = score(res[1], res[0])
		o["reference"], o["components"] = res[1], comp
	}
	o["ratio"] = ratio
	b, _ := json.MarshalIndent(o, "", " ")
	if *out != "" {
		os.WriteFile(*out, b, 0o644)
	}
	fmt.Println(string(b))
	fmt.Printf("RATIO=%.5f\n", ratio)
}
