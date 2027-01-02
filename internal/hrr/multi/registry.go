package multi

import (
	"fmt"
	"slices"
	"sync"
)

// Extractors make themselves known by name, in an init function of their
// package, so that the fusion can be told which one to use.
var registry = struct {
	sync.Mutex
	m map[string]func() Extractor
}{m: map[string]func() Extractor{}}

// Register makes an extractor known by name. A name is given once.
func Register(name string, f func() Extractor) {
	registry.Lock()
	defer registry.Unlock()
	if _, ok := registry.m[name]; ok {
		panic(fmt.Sprintf("multi: extractor %q registered twice", name))
	}
	registry.m[name] = f
}

// Lookup makes a new extractor of that name.
func Lookup(name string) (Extractor, bool) {
	registry.Lock()
	f, ok := registry.m[name]
	registry.Unlock()
	if !ok {
		return nil, false
	}
	return f(), true
}

// Names lists the known extractors, in order.
func Names() []string {
	registry.Lock()
	defer registry.Unlock()
	o := make([]string, 0, len(registry.m))
	for k := range registry.m {
		o = append(o, k)
	}
	slices.Sort(o)
	return o
}
