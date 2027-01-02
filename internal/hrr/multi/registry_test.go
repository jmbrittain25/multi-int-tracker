package multi

import (
	"slices"
	"testing"
)

type nothing struct{}

func (nothing) Name() string                   { return "nothing" }
func (nothing) Summarize(looks []Look) Summary { return Empty(len(looks)) }
func (nothing) Same(a, b *Summary) float64     { return 0 }

func TestRegistry(t *testing.T) {
	if _, ok := Lookup("no such"); ok {
		t.Fatal("found an extractor never registered")
	}
	Register("nothing", func() Extractor { return nothing{} })
	x, ok := Lookup("nothing")
	if !ok || x.Name() != "nothing" {
		t.Fatal("registered extractor not found")
	}
	if !slices.Contains(Names(), "nothing") {
		t.Fatalf("names %v", Names())
	}
}
