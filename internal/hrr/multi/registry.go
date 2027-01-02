package multi

import (
	"sort"
	"sync"
)

var (
	regMu    sync.Mutex
	registry = map[string]func() Extractor{}
)

// Register makes an extractor known by name. A second one of a name replaces the first.
func Register(name string, f func() Extractor) {
	regMu.Lock()
	defer regMu.Unlock()
	registry[name] = f
}

// Lookup makes a new extractor of a name that was registered.
func Lookup(name string) (Extractor, bool) {
	regMu.Lock()
	f, ok := registry[name]
	regMu.Unlock()
	if !ok {
		return nil, false
	}
	return f(), true
}

// Names lists the extractors that are registered.
func Names() []string {
	regMu.Lock()
	defer regMu.Unlock()
	var o []string
	for n := range registry {
		o = append(o, n)
	}
	sort.Strings(o)
	return o
}

// Featured is an extractor whose calibrated parts can be taught again: it gives
// the raw numbers behind NoiseProb and Same.
type Featured interface {
	// LookFeatures are the numbers behind NoiseProb, one row for each look.
	LookFeatures(looks []Look, s *Summary) [][]float64
	// PairFeatures are the numbers behind Same.
	PairFeatures(a, b *Summary) []float64
}
