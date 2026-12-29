package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// Spec controls how the mock answers one request. Specs are registered out of band
// and looked up by an opaque id carried in the request's "user" field.
type Spec struct {
	HeaderDelay time.Duration
	Tokens      int
	Gap         time.Duration
	Status      int
	Lockstep    chan struct{} // if set, mock waits for a signal after the first event
	Canceled    chan struct{} // if set, mock holds the stream open until the client goes away
	Hold        time.Duration
}

type Seen struct {
	Path   string
	Header http.Header
	Body   []byte
	Model  string
}

type Mock struct {
	Name       string
	Models     []string
	probeDelay atomic.Int64
	mu         sync.Mutex
	specs      map[string]*Spec
	last       Seen
	hits       atomic.Int64
	record     atomic.Bool
	cache      sync.Map
	srv        *http.Server
	Addr       string
}

func newMock(name string, models ...string) *Mock {
	m := &Mock{Name: name, Models: models, specs: map[string]*Spec{}}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	m.Addr = ln.Addr().String()
	m.srv = &http.Server{Handler: m}
	go m.srv.Serve(ln)
	return m
}

func (m *Mock) URL() string { return "http://" + m.Addr }

func (m *Mock) set(id string, s *Spec) {
	m.mu.Lock()
	m.specs[id] = s
	m.mu.Unlock()
}

func (m *Mock) seen() Seen {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.last
}

func sseEvents(anthropic bool, backend, model string, n int) [][]byte {
	var ev [][]byte
	if anthropic {
		ev = append(ev, []byte(fmt.Sprintf("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":%q,\"content\":[]}}\n\n", model)))
		ev = append(ev, []byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"))
		for i := 0; i < n; i++ {
			ev = append(ev, []byte(fmt.Sprintf("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"tok%d zażółć \"}}\n\n", i)))
		}
		ev = append(ev, []byte("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"))
		ev = append(ev, []byte("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))
		return ev
	}
	for i := 0; i < n; i++ {
		ev = append(ev, []byte(fmt.Sprintf("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":%q,\"system_fingerprint\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok%d zażółć \"},\"finish_reason\":null}]}\n\n", model, backend, i)))
	}
	return append(ev, []byte("data: [DONE]\n\n"))
}

func (m *Mock) events(anthropic bool, model string, n int) [][]byte {
	k := strconv.FormatBool(anthropic) + model + strconv.Itoa(n)
	if v, ok := m.cache.Load(k); ok {
		return v.([][]byte)
	}
	ev := sseEvents(anthropic, m.Name, model, n)
	m.cache.Store(k, ev)
	return ev
}

func (m *Mock) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Mock-Backend", m.Name)
	if r.URL.Path == "/v1/models" {
		if d := time.Duration(m.probeDelay.Load()); d > 0 {
			time.Sleep(d)
		}
		var data []map[string]string
		for _, id := range m.Models {
			data = append(data, map[string]string{"id": id, "object": "model"})
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
		return
	}
	body, _ := io.ReadAll(r.Body)
	if r.Method == http.MethodGet {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, "{\"backend\":%q,\"path\":%q}", m.Name, r.URL.RequestURI())
		return
	}
	m.hits.Add(1)
	var p struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
		User   string `json:"user"`
	}
	json.Unmarshal(body, &p)
	m.mu.Lock()
	s := m.specs[p.User]
	if m.record.Load() {
		m.last = Seen{Path: r.URL.RequestURI(), Header: r.Header.Clone(), Body: body, Model: p.Model}
	}
	m.mu.Unlock()
	if s == nil {
		s = &Spec{Tokens: 1}
	}
	w.Header().Set("X-Mock-Model", p.Model)
	if s.HeaderDelay > 0 {
		select {
		case <-time.After(s.HeaderDelay):
		case <-r.Context().Done():
			return
		}
	}
	anthropic := bytes.HasSuffix([]byte(r.URL.Path), []byte("/messages"))
	if s.Status != 0 {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(s.Status)
		fmt.Fprintf(w, "{\"error\":{\"message\":\"mock error\",\"type\":\"invalid_request_error\"}}")
		return
	}
	if !p.Stream {
		w.Header().Set("Content-Type", "application/json")
		h := sha256.Sum256(body)
		if anthropic {
			fmt.Fprintf(w, "{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":%q,\"content\":[{\"type\":\"text\",\"text\":\"hello\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}", p.Model)
		} else {
			fmt.Fprintf(w, "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"model\":%q,\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hello\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"total_tokens\":4},\"h\":%q}", p.Model, hex.EncodeToString(h[:4]))
		}
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	fl := w.(http.Flusher)
	for i, e := range m.events(anthropic, p.Model, s.Tokens) {
		if _, err := w.Write(e); err != nil {
			return
		}
		fl.Flush()
		if i == 0 && s.Lockstep != nil {
			select {
			case <-s.Lockstep:
			case <-time.After(3 * time.Second):
			}
		}
		if i == 0 && s.Canceled != nil {
			select {
			case <-r.Context().Done():
				close(s.Canceled)
			case <-time.After(5 * time.Second):
			}
			return
		}
		if s.Gap > 0 {
			time.Sleep(s.Gap)
		}
	}
}

// Shim is a TCP front for a mock that can simulate a crashed peer (refused)
// or a sleeping peer (packets silently dropped).
type Shim struct {
	target string
	port   int
	mu     sync.Mutex
	ln     net.Listener
	conns  map[net.Conn]bool
	frozen atomic.Bool
	bhfd   int
	fill   []net.Conn
}

func newShim(target string) *Shim {
	s := &Shim{target: target, conns: map[net.Conn]bool{}, bhfd: -1}
	s.Up()
	return s
}

func (s *Shim) Addr() string { return "127.0.0.1:" + strconv.Itoa(s.port) }
func (s *Shim) URL() string  { return "http://" + s.Addr() }

func (s *Shim) listen() {
	ln, err := net.Listen("tcp", s.Addr())
	if err != nil {
		panic(err)
	}
	s.ln = ln
	s.port = ln.Addr().(*net.TCPAddr).Port
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			u, err := net.Dial("tcp", s.target)
			if err != nil {
				c.Close()
				continue
			}
			s.mu.Lock()
			s.conns[c], s.conns[u] = true, true
			s.mu.Unlock()
			go s.pipe(c, u)
			go s.pipe(u, c)
		}
	}()
}

func (s *Shim) pipe(dst, src net.Conn) {
	buf := make([]byte, 32<<10)
	for {
		n, err := src.Read(buf)
		for s.frozen.Load() {
			time.Sleep(5 * time.Millisecond)
		}
		if n > 0 {
			if _, werr := dst.Write(buf[:n]); werr != nil {
				break
			}
		}
		if err != nil {
			break
		}
	}
	dst.Close()
	src.Close()
	s.mu.Lock()
	delete(s.conns, dst)
	delete(s.conns, src)
	s.mu.Unlock()
}

func (s *Shim) teardown() {
	s.mu.Lock()
	if s.ln != nil {
		s.ln.Close()
		s.ln = nil
	}
	for c := range s.conns {
		c.(*net.TCPConn).SetLinger(0)
		c.Close()
	}
	s.conns = map[net.Conn]bool{}
	s.mu.Unlock()
	s.frozen.Store(false)
	for _, c := range s.fill {
		c.Close()
	}
	s.fill = nil
	if s.bhfd >= 0 {
		syscall.Close(s.bhfd)
		s.bhfd = -1
	}
}

func (s *Shim) Up()   { s.teardown(); s.listen() }
func (s *Shim) Down() { s.teardown() }

// Sleep freezes open connections and makes new SYNs go unanswered by filling
// the accept queue of a backlog-0 listener.
func (s *Shim) Sleep() {
	s.frozen.Store(true)
	s.mu.Lock()
	if s.ln != nil {
		s.ln.Close()
		s.ln = nil
	}
	s.mu.Unlock()
	fd, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_STREAM|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		panic(err)
	}
	syscall.SetsockoptInt(fd, syscall.SOL_SOCKET, syscall.SO_REUSEADDR, 1)
	if err := syscall.Bind(fd, &syscall.SockaddrInet4{Addr: [4]byte{127, 0, 0, 1}, Port: s.port}); err != nil {
		fmt.Fprintln(os.Stderr, "bind:", err)
		panic(err)
	}
	syscall.Listen(fd, 0)
	s.bhfd = fd
	for i := 0; i < 20; i++ {
		c, err := net.DialTimeout("tcp", s.Addr(), 50*time.Millisecond)
		if err != nil {
			return
		}
		s.fill = append(s.fill, c)
	}
	panic("could not fill backlog")
}
