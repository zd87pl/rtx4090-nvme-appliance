package main

import (
	"bytes"
	"io"
	"net/http"
	"sync"
)

const proxyBufferSize = 32 * 1024

// syncBufferPool reuses the copy buffers allocated by httputil.ReverseProxy.
type syncBufferPool struct {
	pool sync.Pool
}

func newSyncBufferPool() *syncBufferPool {
	return &syncBufferPool{pool: sync.Pool{
		New: func() any { return make([]byte, proxyBufferSize) },
	}}
}

func (p *syncBufferPool) Get() []byte {
	return p.pool.Get().([]byte)
}

func (p *syncBufferPool) Put(b []byte) {
	p.pool.Put(b)
}

// readRequestBody pre-grows the destination buffer when Content-Length gives a
// useful bound, while MaxBytesReader retains the existing size enforcement.
func readRequestBody(w http.ResponseWriter, r *http.Request, maxBytes int64) ([]byte, error) {
	var buf bytes.Buffer
	if r.ContentLength > 0 && r.ContentLength <= maxBytes && uint64(r.ContentLength) <= uint64(^uint(0)>>1) {
		buf.Grow(int(r.ContentLength))
	}
	_, err := io.Copy(&buf, http.MaxBytesReader(w, r.Body, maxBytes))
	return buf.Bytes(), err
}
