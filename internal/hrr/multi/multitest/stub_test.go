package multitest

import (
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// look is one look at aspect a of a thing whose extent along the line of sight
// is so many metres, at half a metre a bin; 0 is a look at nothing.
func look(a, extent float64) multi.Look {
	l := multi.Look{Aspect: a, Bin: 0.5, Resolution: 0.6, Noise: 1, RefBin: 300, Power: make([]float64, 600)}
	for i := range l.Power {
		l.Power[i] = 1
	}
	n := int(extent / l.Bin)
	for i := 300 - n/2; i < 300-n/2+n; i++ {
		l.Power[i] = 100
	}
	return l
}

func TestStub(t *testing.T) {
	x, ok := multi.Lookup("stub")
	if !ok {
		t.Fatal("the stub did not register")
	}
	// A 30 m boat: 30 m seen from the bow, less from the side.
	a := x.Summarize([]multi.Look{look(0, 30), look(60, 17), look(90, 6), look(45, 0)})
	if math.Abs(a.Length-30) > 2 {
		t.Errorf("length %.1f of a 30 m boat", a.Length)
	}
	if a.NoiseProb[3] < 0.8 || a.NoiseProb[0] > 0.1 {
		t.Errorf("noise %v", a.NoiseProb)
	}
	b := x.Summarize([]multi.Look{look(10, 29), look(120, 14)})
	c := x.Summarize([]multi.Look{look(0, 120), look(30, 100)})
	if s := x.Same(&a, &b); s <= 0 {
		t.Errorf("two looks at one length: %.2f", s)
	}
	if s := x.Same(&a, &c); s >= 0 {
		t.Errorf("30 m and 120 m: %.2f", s)
	}
	var best int
	for i, v := range c.ClassLL {
		if v > c.ClassLL[best] {
			best = i
		}
	}
	if e := x.Summarize(nil); !math.IsNaN(e.Length) {
		t.Error("nothing was read as", e.Length)
	}
}

func BenchmarkSummarize(b *testing.B) {
	looks := make([]multi.Look, 26) // as many as a piece has on average
	for i := range looks {
		looks[i] = look(float64(7*i), 20)
	}
	for b.Loop() {
		Stub{}.Summarize(looks)
	}
}

func BenchmarkSame(b *testing.B) {
	x := Stub{}.Summarize([]multi.Look{look(0, 30)})
	y := Stub{}.Summarize([]multi.Look{look(0, 40)})
	for b.Loop() {
		Stub{}.Same(&x, &y)
	}
}
