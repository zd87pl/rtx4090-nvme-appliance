package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func backend(t *testing.T, name string, models []string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		var data []map[string]string
		for _, m := range models {
			data = append(data, map[string]string{"id": m})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
	})
	echo := func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var p struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.Unmarshal(body, &p)
		if p.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			for i := 0; i < 3; i++ {
				fmt.Fprintf(w, "data: %s:%s:%d\n\n", name, p.Model, i)
				w.(http.Flusher).Flush()
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]string{"backend": name, "model": p.Model, "path": r.URL.Path})
	}
	for _, p := range []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"} {
		mux.HandleFunc(p, echo)
	}
	return httptest.NewServer(mux)
}

func setup(t *testing.T, node string, m5Online bool) (*httptest.Server, func()) {
	rtx := backend(t, "rtx", []string{"qwen3-coder-30b", "deepseek-v4.1-flash"})
	m5 := backend(t, "m5", []string{"mlx-community/Qwen4-35B-A3B"})
	cfg := defaultConfig(node)
	cfg.RTXUpstream = rtx.URL
	cfg.HealthCacheMs = 0
	if m5Online {
		cfg.M5Upstream = m5.URL
	} else {
		m5.Close()
		cfg.M5Upstream = "http://127.0.0.1:1"
	}
	rt, err := NewRouter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(rt)
	return front, func() { front.Close(); rtx.Close(); m5.Close() }
}

func post(t *testing.T, url, path, model string, stream bool) (int, string, http.Header) {
	t.Helper()
	body := fmt.Sprintf(`{"model":%q,"stream":%v,"messages":[{"role":"user","content":"hi"}]}`, model, stream)
	resp, err := http.Post(url+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b), resp.Header
}

func TestRoutingRTXNodeM5Offline(t *testing.T) {
	front, done := setup(t, "rtx", false)
	defer done()
	cases := []struct {
		model, path string
		wantCode    int
		wantBody    string
	}{
		{"qwen3-coder-30b", "/v1/chat/completions", 200, `"backend":"rtx","model":"qwen3-coder-30b"`},
		{"coder", "/v1/chat/completions", 200, `"model":"qwen3-coder-30b"`},
		{"fast", "/v1/completions", 200, `"model":"qwen3-coder-30b"`},
		{"frontier", "/v1/chat/completions", 200, `"model":"deepseek-v4.1-flash"`},
		{"rtx/deepseek-v4.1-flash", "/v1/responses", 200, `"model":"deepseek-v4.1-flash"`},
		{"auto", "/v1/chat/completions", 200, `"backend":"rtx","model":"qwen3-coder-30b"`},
		{"mac", "/v1/messages", 200, `"backend":"rtx","model":"qwen3-coder-30b"`},
		{"m5/anything", "/v1/chat/completions", 503, "offline"},
		{"deepseek-v4.1-flash", "/v1/messages", 200, `"path":"/v1/messages"`},
	}
	for _, c := range cases {
		code, body, _ := post(t, front.URL, c.path, c.model, false)
		if code != c.wantCode || !strings.Contains(body, c.wantBody) {
			t.Errorf("%s %s: got %d %s, want %d containing %s", c.path, c.model, code, body, c.wantCode, c.wantBody)
		}
	}
}

func TestRoutingM5Online(t *testing.T) {
	front, done := setup(t, "rtx", true)
	defer done()
	for _, m := range []string{"mac", "auto", "mlx-community/Qwen4-35B-A3B"} {
		code, body, hdr := post(t, front.URL, "/v1/chat/completions", m, false)
		if code != 200 || !strings.Contains(body, `"backend":"m5"`) || hdr.Get("X-LLM-Router-Backend") != "m5" {
			t.Errorf("%s: got %d %s", m, code, body)
		}
	}
	_, body, _ := post(t, front.URL, "/v1/chat/completions", "m5/custom-model", false)
	if !strings.Contains(body, `"backend":"m5","model":"custom-model"`) {
		t.Errorf("prefix strip failed: %s", body)
	}
	resp, _ := http.Get(front.URL + "/v1/models")
	b, _ := io.ReadAll(resp.Body)
	for _, want := range []string{"qwen3-coder-30b", "deepseek-v4.1-flash", "mlx-community/Qwen4-35B-A3B", "m5/mlx-community/Qwen4-35B-A3B", `"auto"`, `"frontier"`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("models missing %s: %s", want, b)
		}
	}
}

func TestStreaming(t *testing.T) {
	front, done := setup(t, "rtx", false)
	defer done()
	code, body, hdr := post(t, front.URL, "/v1/chat/completions", "coder", true)
	if code != 200 || !strings.Contains(hdr.Get("Content-Type"), "text/event-stream") || strings.Count(body, "data: rtx:qwen3-coder-30b") != 3 || !strings.Contains(body, "[DONE]") {
		t.Errorf("stream: %d %s %s", code, hdr.Get("Content-Type"), body)
	}
}

func TestMacNode(t *testing.T) {
	front, done := setup(t, "mac", true)
	defer done()
	_, body, _ := post(t, front.URL, "/v1/chat/completions", "frontier", false)
	if !strings.Contains(body, `"backend":"rtx","model":"deepseek-v4.1-flash"`) {
		t.Errorf("mac frontier: %s", body)
	}
	_, body, _ = post(t, front.URL, "/v1/chat/completions", "mac", false)
	if !strings.Contains(body, `"backend":"m5","model":"mlx-community/Qwen4-35B-A3B"`) {
		t.Errorf("mac default: %s", body)
	}
}

func TestHealthPartial(t *testing.T) {
	front, done := setup(t, "rtx", false)
	defer done()
	resp, _ := http.Get(front.URL + "/health")
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 || !strings.Contains(string(b), `"status":"partial"`) {
		t.Errorf("health: %d %s", resp.StatusCode, b)
	}
}
