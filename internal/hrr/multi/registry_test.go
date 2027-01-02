package multi

import (
	"slices"
	"testing"
)

type fake struct{ n string }

func (f fake) Name() string                 { return f.n }
func (fake) Summarize(looks []Look) Summary { return Empty(len(looks)) }
func (fake) Same(a, b *Summary) float64     { return 0 }

func TestRegistry(t *testing.T) {
	Register("fake-b", func() Extractor { return fake{"fake-b"} })
	Register("fake-a", func() Extractor { return fake{"fake-a"} })
	x, ok := Lookup("fake-a")
	if !ok || x.Name() != "fake-a" {
		t.Fatal("fake-a not found")
	}
	if _, ok := Lookup("nothing"); ok {
		t.Error("found what was never registered")
	}
	n := Names()
	if !slices.IsSorted(n) || !slices.Contains(n, "fake-a") || !slices.Contains(n, "fake-b") {
		t.Error("names", n)
	}
	defer func() {
		if recover() == nil {
			t.Error("a name was registered twice")
		}
	}()
	Register("fake-a", func() Extractor { return fake{"fake-a"} })
}
