package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// m5AliasFallback returns the fallback for an M5 alias. Explicit m5/ model
// requests and aliases without a fallback must never be retried on rtx.
func (rt *Router) m5AliasFallback(model string) (string, bool) {
	a, ok := rt.cfg.Aliases[strings.ToLower(strings.TrimSpace(model))]
	if !ok || a.Backend != backendM5 || a.Fallback == "" {
		return "", false
	}
	return a.Fallback, true
}

// isConnectionFailure distinguishes transport connection failures from request
// cancellation and other errors which should retain the normal proxy error path.
func isConnectionFailure(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		switch opErr.Op {
		case "dial", "read", "write":
			return true
		}
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
}

// trackingResponseWriter lets the error hook distinguish a failure before the
// first response byte from a failure after streaming has started.
type trackingResponseWriter struct {
	http.ResponseWriter
	wrote bool
}

func (w *trackingResponseWriter) WriteHeader(status int) {
	w.wrote = true
	w.ResponseWriter.WriteHeader(status)
}

func (w *trackingResponseWriter) Write(p []byte) (int, error) {
	w.wrote = true
	return w.ResponseWriter.Write(p)
}

func (w *trackingResponseWriter) Flush() {
	w.wrote = true
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *trackingResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

// CloseNotify preserves the optional interface used by older ReverseProxy
// implementations for propagating client cancellation.
func (w *trackingResponseWriter) CloseNotify() <-chan bool {
	if cn, ok := w.ResponseWriter.(http.CloseNotifier); ok {
		return cn.CloseNotify()
	}
	return nil
}

// markM5Offline makes subsequent requests use the alias fallback while the
// normal health cache is valid. HealthCacheMs=0 still forces fresh probes.
func (rt *Router) markM5Offline(err error) {
	rt.mu.Lock()
	rt.cacheM5.OK = false
	if err != nil {
		rt.cacheM5.Error = cleanErr(err)
	}
	rt.cacheAt = time.Now()
	rt.mu.Unlock()
}

// serveM5Alias proxies an M5 alias request and, if the connection fails before
// any response is written, retries the same request on rtx with the fallback
// model. The proxy is copied per request so the shared proxy remains unchanged.
func (rt *Router) serveM5Alias(w http.ResponseWriter, r *http.Request, payload map[string]json.RawMessage, model, fallback, incomingHop string) {
	base := rt.m5Prox
	proxy := *base
	tracked := &trackingResponseWriter{ResponseWriter: w}
	failed := false
	var proxyErr error

	proxy.ErrorHandler = func(w http.ResponseWriter, req *http.Request, err error) {
		if !tracked.wrote && isConnectionFailure(err) {
			failed = true
			proxyErr = err
			return
		}
		if base.ErrorHandler != nil {
			base.ErrorHandler(w, req, err)
			return
		}
		writeErr(w, http.StatusBadGateway, fmt.Sprintf("m5 backend unreachable: %v", err), "upstream_unreachable")
	}
	proxy.ServeHTTP(tracked, r)
	if !failed {
		return
	}

	rt.markM5Offline(proxyErr)
	if incomingHop != "" && rt.isRemote(backendRTX) {
		writeErr(w, http.StatusLoopDetected,
			fmt.Sprintf("routing loop prevented: model %q already crossed from the peer router and would be sent back to %s", model, backendRTX),
			"routing_loop")
		return
	}

	if payload == nil {
		payload = make(map[string]json.RawMessage)
	}
	enc, err := json.Marshal(fallback)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "could not rebuild fallback request: "+err.Error(), "upstream_unreachable")
		return
	}
	payload["model"] = enc
	nb, err := json.Marshal(payload)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "could not rebuild fallback request: "+err.Error(), "upstream_unreachable")
		return
	}

	r.Body = io.NopCloser(bytes.NewReader(nb))
	r.ContentLength = int64(len(nb))
	r.Header.Set("Content-Length", fmt.Sprint(len(nb)))
	r.Header.Del("Accept-Encoding")
	if rt.isRemote(backendRTX) {
		r.Header.Set(hopHeader, rt.cfg.Node)
	} else {
		r.Header.Del(hopHeader)
	}
	w.Header().Set("X-LLM-Router-Backend", backendRTX)
	w.Header().Set("X-LLM-Router-Model", fallback)
	rt.proxyFor(backendRTX).ServeHTTP(w, r)
}
