package multi

import (
	"sort"
	"sync"
)

var (
	regMu    sync.Mutex
	registry = map[string]func() Extractor{}
)

// Register makes an extractor known by name, so that the fusion and the tools
// can choose it by a setting. A second registration of a name replaces the first.
func Register(name string, f func() Extractor) {
	regMu.Lock()
	defer regMu.Unlock()
	registry[name] = f
}

// Lookup makes the extractor of a name, if one was registered.
func Lookup(name string) (Extractor, bool) {
	regMu.Lock()
	f, ok := registry[name]
	regMu.Unlock()
	if !ok {
		return nil, false
	}
	return f(), true
}

// Names lists the registered extractors, in order.
func Names() []string {
	regMu.Lock()
	defer regMu.Unlock()
	o := make([]string, 0, len(registry))
	for n := range registry {
		o = append(o, n)
	}
	sort.Strings(o)
	return o
}
