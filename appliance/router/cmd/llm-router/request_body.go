package main

import (
	"bytes"
	"encoding/json"
	"errors"
)

var errInvalidRequestBody = errors.New("request body must be a JSON object")

// requestPayload keeps the original body and, for ordinary JSON objects, the
// location of the top-level model value so it can be replaced without decoding
// and re-encoding the rest of the request.
type requestPayload struct {
	body       []byte
	model      string
	object     bool
	payload    map[string]json.RawMessage
	open       int
	modelStart int
	modelEnd   int
	hasModel   bool
	hasKeys    bool
	splice     bool
}

type modelScan struct {
	start, end int
	hasModel   bool
	hasKeys    bool
	simple     bool
}

func parseRequestPayload(body []byte) (requestPayload, error) {
	p := requestPayload{body: body, modelStart: -1, modelEnd: -1}
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return p, nil
	}
	if !json.Valid(body) || trimmed[0] != '{' {
		return p, errInvalidRequestBody
	}

	p.object = true
	p.open = bytes.IndexByte(body, '{')
	scan, ok := scanTopLevelModel(body)
	if !ok || !scan.simple {
		// Escaped keys, duplicate model keys, and anything the fast scanner does
		// not understand retain the original map-based behavior.
		if err := json.Unmarshal(body, &p.payload); err != nil {
			return p, err
		}
		if raw, ok := p.payload["model"]; ok {
			_ = json.Unmarshal(raw, &p.model)
		}
		return p, nil
	}

	p.splice = true
	p.hasModel = scan.hasModel
	p.hasKeys = scan.hasKeys
	p.modelStart, p.modelEnd = scan.start, scan.end
	if p.hasModel {
		_ = json.Unmarshal(body[p.modelStart:p.modelEnd], &p.model)
	}
	return p, nil
}

// withModel returns a payload whose model has been replaced. Ordinary objects
// are edited in place at the byte level; unusual objects use the old map path.
func (p requestPayload) withModel(model string) requestPayload {
	if !p.object {
		return p
	}
	enc, err := json.Marshal(model)
	if err != nil {
		return p
	}
	if !p.splice {
		if p.payload == nil {
			return p
		}
		p.payload["model"] = enc
		body, err := json.Marshal(p.payload)
		if err != nil {
			return p
		}
		p.body = body
		p.model = model
		p.hasModel = true
		return p
	}

	if p.hasModel {
		start, end := p.modelStart, p.modelEnd
		body := make([]byte, 0, len(p.body)-(end-start)+len(enc))
		body = append(body, p.body[:start]...)
		body = append(body, enc...)
		body = append(body, p.body[end:]...)
		p.body = body
		p.modelEnd = start + len(enc)
		p.model = model
		return p
	}

	// A missing model is unusual for routed requests, but handle it without
	// disturbing any existing keys.
	const prefix = `"model":`
	at := p.open + 1
	extra := len(prefix) + len(enc)
	if p.hasKeys {
		extra++
	}
	body := make([]byte, 0, len(p.body)+extra)
	body = append(body, p.body[:at]...)
	body = append(body, prefix...)
	body = append(body, enc...)
	if p.hasKeys {
		body = append(body, ',')
	}
	body = append(body, p.body[at:]...)
	p.body = body
	p.modelStart = at + len(prefix)
	p.modelEnd = p.modelStart + len(enc)
	p.model = model
	p.hasModel = true
	p.hasKeys = true
	return p
}

func skipSpace(s []byte, i int) int {
	for i < len(s) {
		switch s[i] {
		case ' ', '\t', '\r', '\n':
			i++
		default:
			return i
		}
	}
	return i
}

// scanString returns the byte after a JSON string and whether it had escapes.
func scanString(s []byte, i int) (int, bool, bool) {
	if i >= len(s) || s[i] != '"' {
		return i, false, false
	}
	escaped := false
	for j := i + 1; j < len(s); j++ {
		switch s[j] {
		case '\\':
			escaped = true
			j++
		case '"':
			return j + 1, escaped, true
		}
	}
	return i, escaped, false
}

// skipValue skips one already-validated JSON value and returns its end offset.
func skipValue(s []byte, i int) (int, bool) {
	i = skipSpace(s, i)
	if i >= len(s) {
		return i, false
	}
	switch s[i] {
	case '"':
		end, _, ok := scanString(s, i)
		return end, ok
	case '{':
		i = skipSpace(s, i+1)
		if i < len(s) && s[i] == '}' {
			return i + 1, true
		}
		for {
			end, _, ok := scanString(s, i)
			if !ok {
				return i, false
			}
			i = skipSpace(s, end)
			if i >= len(s) || s[i] != ':' {
				return i, false
			}
			end, ok = skipValue(s, i+1)
			if !ok {
				return i, false
			}
			i = skipSpace(s, end)
			if i < len(s) && s[i] == '}' {
				return i + 1, true
			}
			if i >= len(s) || s[i] != ',' {
				return i, false
			}
			i = skipSpace(s, i+1)
		}
	case '[':
		i = skipSpace(s, i+1)
		if i < len(s) && s[i] == ']' {
			return i + 1, true
		}
		for {
			end, ok := skipValue(s, i)
			if !ok {
				return i, false
			}
			i = skipSpace(s, end)
			if i < len(s) && s[i] == ']' {
				return i + 1, true
			}
			if i >= len(s) || s[i] != ',' {
				return i, false
			}
			i = skipSpace(s, i+1)
		}
	default:
		start := i
		for i < len(s) {
			switch s[i] {
			case ' ', '\t', '\r', '\n', ',', ']', '}':
				return i, i > start
			default:
				i++
			}
		}
		return i, i > start
	}
}

// scanTopLevelModel finds only an unescaped, unique top-level "model" key.
// Nested values are skipped rather than decoded.
func scanTopLevelModel(s []byte) (modelScan, bool) {
	result := modelScan{start: -1, end: -1, simple: true}
	i := skipSpace(s, 0)
	if i >= len(s) || s[i] != '{' {
		return result, false
	}
	i = skipSpace(s, i+1)
	if i < len(s) && s[i] == '}' {
		return result, true
	}
	for {
		keyStart := i
		keyEnd, escaped, ok := scanString(s, i)
		if !ok {
			return result, false
		}
		if escaped {
			result.simple = false
		}
		isModel := !escaped && bytes.Equal(s[keyStart:keyEnd], []byte(`"model"`))
		i = skipSpace(s, keyEnd)
		if i >= len(s) || s[i] != ':' {
			return result, false
		}
		valueStart := skipSpace(s, i+1)
		valueEnd, ok := skipValue(s, valueStart)
		if !ok {
			return result, false
		}
		result.hasKeys = true
		if isModel {
			if result.hasModel {
				result.simple = false
			}
			result.hasModel = true
			result.start, result.end = valueStart, valueEnd
		}
		i = skipSpace(s, valueEnd)
		if i < len(s) && s[i] == '}' {
			return result, true
		}
		if i >= len(s) || s[i] != ',' {
			return result, false
		}
		i = skipSpace(s, i+1)
	}
}
