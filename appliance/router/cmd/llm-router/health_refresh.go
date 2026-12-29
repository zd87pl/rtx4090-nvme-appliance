package main

import (
	"context"
	"sync"
	"time"
)

// probeStatuses probes both backends concurrently without tying the probes to
// the lifetime of the request which triggered them.
func (rt *Router) probeStatuses(ctx context.Context) (backendStatus, backendStatus) {
	pctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Duration(rt.cfg.ProbeTimeoutMs)*time.Millisecond+time.Second)
	defer cancel()
	var a, b backendStatus
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); a = rt.probe(pctx, rt.cfg.RTXUpstream, backendRTX) }()
	go func() { defer wg.Done(); b = rt.probe(pctx, rt.cfg.M5Upstream, backendM5) }()
	wg.Wait()
	return a, b
}

// refreshStatuses updates an expired cache in the background. If another
// request has already replaced the cache (notably with HealthCacheMs=0), keep
// that newer result instead of overwriting it with this older probe round.
func (rt *Router) refreshStatuses(cacheAt time.Time) {
	a, b := rt.probeStatuses(context.Background())
	rt.mu.Lock()
	if rt.cacheAt.Equal(cacheAt) {
		rt.cacheAt, rt.cacheRTX, rt.cacheM5 = time.Now(), a, b
	}
	rt.refreshing = false
	rt.mu.Unlock()
}
