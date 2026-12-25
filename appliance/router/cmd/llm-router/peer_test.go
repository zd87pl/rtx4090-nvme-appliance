package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// Two routers pointing at each other (rtx -> mac mirror, mac mirror -> rtx) must not loop.
func TestPeerRoutersNoLoop(t *testing.T) {
	rtxBackend := backend(t, "rtx", []string{"qwen3-coder-30b", "deepseek-v4.1-flash"})
	m5Backend := backend(t, "m5", []string{"benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit"})
	defer rtxBackend.Close()
	defer m5Backend.Close()

	rtxCfg := defaultConfig("rtx")
	rtxCfg.RTXUpstream = rtxBackend.URL
	rtxCfg.HealthCacheMs = 0
	rtxRouter, _ := NewRouter(rtxCfg)
	rtxFront := httptest.NewServer(rtxRouter)
	defer rtxFront.Close()

	macCfg := defaultConfig("mac")
	macCfg.M5Upstream = m5Backend.URL
	macCfg.RTXUpstream = rtxFront.URL
	macCfg.M5DefaultModel = "benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit"
	macCfg.HealthCacheMs = 0
	macRouter, _ := NewRouter(macCfg)
	macFront := httptest.NewServer(macRouter)
	defer macFront.Close()

	rtxCfg.M5Upstream = macFront.URL
	rtxCfg.M5DefaultModel = "benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit"
	updated, _ := NewRouter(rtxCfg)
	rtxRouter.cfg = updated.cfg
	rtxRouter.m5Prox = updated.m5Prox

	cases := []struct{ front, model, backend string }{
		{rtxFront.URL, "benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit", "m5"},
		{rtxFront.URL, "mac", "m5"},
		{rtxFront.URL, "qwen3-coder-30b", "rtx"},
		{macFront.URL, "qwen3-coder-30b", "rtx"},
		{macFront.URL, "coder", "rtx"},
		{macFront.URL, "frontier", "rtx"},
		{macFront.URL, "mac", "m5"},
		{macFront.URL, "benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit", "m5"},
	}
	for _, c := range cases {
		code, body, hdr := post(t, c.front, "/v1/chat/completions", c.model, false)
		if code != 200 || !strings.Contains(body, `"backend":"`+c.backend+`"`) {
			t.Errorf("%s via %s: %d %s", c.model, c.front, code, body)
		}
		_ = hdr
	}
	resp, _ := http.Get(rtxFront.URL + "/v1/models")
	b, _ := io.ReadAll(resp.Body)
	var list struct {
		Data []modelEntry `json:"data"`
	}
	_ = json.Unmarshal(b, &list)
	owners := map[string]string{}
	for _, m := range list.Data {
		owners[m.ID] = m.OwnedBy
	}
	if owners["benthecarman/Qwen4-35B-A3B-uncensored-MLX-8bit"] != "m5-max" || owners["qwen3-coder-30b"] != "rtx" {
		t.Errorf("owners: %v", owners)
	}
}
