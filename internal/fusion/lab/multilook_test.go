package lab

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
)

func TestNPZReadsWhatItWrites(t *testing.T) {
	z := NewNPZ()
	z.F64("a", []float64{1.5, math.NaN(), -2})
	z.F32s("b", []float32{1, 2, 3, 4, 5, 6}, 3)
	z.I32("c", []int32{-7, 8})
	z.I8("d", []int8{-1, 2})
	z.Bool("e", []bool{true, false})
	z.Strings("f", []string{"car", "tanker"})
	p := filepath.Join(t.TempDir(), "x.npz")
	if err := z.Save(p); err != nil {
		t.Fatal(err)
	}
	r, err := ReadNPZ(p)
	if err != nil {
		t.Fatal(err)
	}
	if a := r["a"].Floats(); a[0] != 1.5 || !math.IsNaN(a[1]) || a[2] != -2 {
		t.Errorf("a = %v", a)
	}
	if b := r["b"]; len(b.Shape) != 2 || b.Shape[0] != 2 || b.Shape[1] != 3 || b.Float32s()[5] != 6 {
		t.Errorf("b = %v %v", b.Shape, b.Float32s())
	}
	if c := r["c"].Ints(); c[0] != -7 || c[1] != 8 {
		t.Errorf("c = %v", c)
	}
	if d := r["d"].Ints(); d[0] != -1 {
		t.Errorf("d = %v", d)
	}
	if e := r["e"].Floats(); e[0] != 1 || e[1] != 0 {
		t.Errorf("e = %v", e)
	}
	if f := r["f"].Strings(); f[0] != "car" || f[1] != "tanker" {
		t.Errorf("f = %q", f)
	}
}

func TestPosteriorKeepsToTheDomain(t *testing.T) {
	ll := make([]float64, len(class.All))
	p := Posterior(ll, 1)
	sum := 0.0
	for c, v := range p {
		sum += v
		if v > 0 && !InDomain(c, 1) {
			t.Errorf("%s has %v at sea", class.All[c].ID, v)
		}
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("sum %v", sum)
	}
	if !InDomain(len(class.All)-2, 1) { // amphibious vehicle works at sea too
		t.Error("amphibious vehicle not at sea")
	}
}
