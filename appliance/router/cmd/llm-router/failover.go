package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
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
	mu         sync.Mutex
	wrote      bool
	headerCh   chan struct{}
	headerOnce sync.Once
}

// markWrote records the first response write and notifies the header waiter.
// The once keeps the per-chunk streaming path to a sync.Once fast path.
func (w *trackingResponseWriter) markWrote() {
	w.headerOnce.Do(func() {
		w.mu.Lock()
		w.wrote = true
		if w.headerCh != nil {
			close(w.headerCh)
		}
		w.mu.Unlock()
	})
}

func (w *trackingResponseWriter) hasWritten() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.wrote
}

// suppressAbort reports whether an error caused by our probe cancellation
// should be hidden so the fallback can write the response instead.
func (w *trackingResponseWriter) suppressAbort(abort <-chan struct{}) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.wrote {
		return false
	}
	select {
	case <-abort:
		return true
	default:
		return false
	}
}

// cancelIfNoHeaders cancels the attempt only if no response headers won the
// race with the failed probe.
func (w *trackingResponseWriter) cancelIfNoHeaders(abort chan struct{}, cancel context.CancelFunc) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.wrote {
		return false
	}
	select {
	case <-abort:
		return false
	default:
	}
	close(abort)
	cancel()
	return true
}

func (w *trackingResponseWriter) WriteHeader(status int) {
	w.markWrote()
	w.ResponseWriter.WriteHeader(status)
}

func (w *trackingResponseWriter) Write(p []byte) (int, error) {
	w.markWrote()
	return w.ResponseWriter.Write(p)
}

func (w *trackingResponseWriter) Flush() {
	w.markWrote()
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
// model. A remote peer that accepts a request but never returns headers gets a
// health probe at request start; only a failed probe after a one-second grace
// period cancels that attempt. The proxy is copied per request so the shared
// proxy remains unchanged.
func (rt *Router) serveM5Alias(w http.ResponseWriter, r *http.Request, parsed requestPayload, model, fallback, incomingHop string) {
	base := rt.m5Prox
	proxy := *base
	tracked := &trackingResponseWriter{ResponseWriter: w, headerCh: make(chan struct{})}
	failed := false
	var proxyErr error
	abort := make(chan struct{})

	proxy.ErrorHandler = func(w http.ResponseWriter, req *http.Request, err error) {
		if tracked.suppressAbort(abort) {
			failed = true
			proxyErr = errors.New("m5 health probe failed")
			return
		}
		if !tracked.hasWritten() && isConnectionFailure(err) {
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

	if !rt.isRemote(backendM5) {
		proxy.ServeHTTP(tracked, r)
	} else {
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		proxyReq := r.WithContext(ctx)
		done := make(chan struct{})
		go func() {
			proxy.ServeHTTP(tracked, proxyReq)
			close(done)
		}()

		probeTimeout := time.Duration(rt.cfg.ProbeTimeoutMs) * time.Millisecond
		if probeTimeout < time.Second {
			probeTimeout = time.Second
		}
		probeCtx, probeCancel := context.WithTimeout(r.Context(), probeTimeout)
		defer probeCancel()
		probeCh := make(chan backendStatus, 1)
		go func() {
			probeCh <- rt.probe(probeCtx, rt.cfg.M5Upstream, backendM5)
		}()

		timer := time.NewTimer(time.Second)
		timeout := timer.C
		headers := tracked.headerCh
		probePending := true
		probeFailed := false
		stopTimer := func() {
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
		}
	wait:
		for {
			select {
			case <-done:
				break wait
			case <-headers:
				headers = nil
				timeout = nil
				stopTimer()
			case st := <-probeCh:
				probePending = false
				if st.OK || r.Context().Err() != nil {
					// A healthy peer may be loading a cold model for minutes.
					timeout = nil
					stopTimer()
				} else {
					probeFailed = true
				}
			case <-timeout:
				timeout = nil
				// Prefer a response or an already-completed attempt over acting on
				// the probe when both events become ready together.
				select {
				case <-done:
					break wait
				case <-headers:
					headers = nil
					stopTimer()
					continue
				default:
				}

				if probePending {
					select {
					case <-done:
						break wait
					case <-headers:
						headers = nil
						stopTimer()
						continue
					case st := <-probeCh:
						probePending = false
						if st.OK || r.Context().Err() != nil {
							continue
						}
						probeFailed = true
					}
				}
				if !probeFailed {
					continue
				}

				// Headers may have arrived while the probe was in flight.
				select {
				case <-headers:
					headers = nil
					stopTimer()
					continue
				default:
				}
				select {
				case <-done:
					break wait
				default:
				}
				tracked.cancelIfNoHeaders(abort, cancel)
				<-done
				break wait
			}
		}
		stopTimer()
	}

	// ReverseProxy normally reports the cancellation through ErrorHandler. Keep
	// a final check for custom transports which return without that hook.
	if !failed {
		select {
		case <-abort:
			if !tracked.hasWritten() {
				failed = true
				proxyErr = errors.New("m5 health probe failed")
			}
		default:
		}
	}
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

	parsed = parsed.withModel(fallback)
	nb := parsed.body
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
