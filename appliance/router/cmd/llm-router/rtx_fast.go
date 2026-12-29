package main

import "strings"

// rtxOnlyDecision recognizes requests whose backend is fixed to rtx without
// consulting either backend's health. Other requests still need health state
// for model discovery and fallback decisions.
func (rt *Router) rtxOnlyDecision(model string) (decision, bool) {
	name := strings.TrimSpace(model)
	lower := strings.ToLower(name)

	if a, ok := rt.cfg.Aliases[lower]; ok {
		if a.Backend == backendM5 {
			return decision{}, false
		}
		// route treats every non-m5 alias as an rtx alias.
		return decision{backendRTX, a.Model, "alias " + lower + " -> rtx/" + a.Model}, true
	}

	for _, p := range []string{"rtx/", "rtx:"} {
		if strings.HasPrefix(lower, p) {
			return decision{backendRTX, name[len(p):], "explicit rtx prefix"}, true
		}
	}
	if rt.isRTXModel(name) {
		return decision{backendRTX, name, "rtx model"}, true
	}
	return decision{}, false
}
