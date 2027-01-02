package nn

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/models"
)

// golden is what scripts/hrr/export.py writes: inputs and what ONNX Runtime gave.
type golden struct {
	Model   string                     `json:"model"`
	Version string                     `json:"version"`
	IDs     []string                   `json:"ids"`
	Chips   [][]float32                `json:"chips"`
	Side    [][]float32                `json:"side"`
	Outputs map[string][]float64       `json:"-"`
	Raw     map[string]json.RawMessage `json:"outputs"`
}

func loadGolden(t *testing.T, name string) *golden {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "golden-"+name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var g golden
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	return &g
}

func near(got, want float64) bool {
	return math.Abs(got-want) <= 1e-4*max(1, math.Abs(want))
}

// TestGolden: every built-in model gives what ONNX Runtime gives, within 1e-4.
func TestGolden(t *testing.T) {
	for _, name := range models.Names() {
		t.Run(name, func(t *testing.T) {
			m, err := Named(name)
			if err != nil {
				t.Fatal(err)
			}
			g := loadGolden(t, name)
			if g.Version != m.Version {
				t.Fatalf("golden file is of %s, the model is %s: run scripts/hrr/export.py again", g.Version, m.Version)
			}
			var scalars map[string][]float64
			var vectors map[string][][]float64
			scalars, vectors = map[string][]float64{}, map[string][][]float64{}
			for k, raw := range g.Raw {
				var s []float64
				if json.Unmarshal(raw, &s) == nil {
					scalars[k] = s
					continue
				}
				var v [][]float64
				if err := json.Unmarshal(raw, &v); err != nil {
					t.Fatalf("%s: %v", k, err)
				}
				vectors[k] = v
			}
			if len(g.Chips) < 10 {
				t.Fatalf("only %d golden inputs", len(g.Chips))
			}
			for i := range g.Chips {
				o := m.Run(g.Chips[i], g.Side[i])
				check := func(what string, got, want float64) {
					if !near(got, want) {
						t.Errorf("input %d (%s) %s: %.7g, ONNX Runtime %.7g", i, g.IDs[i], what, got, want)
					}
				}
				check("noise logit", float64(o.NoiseLogit), scalars["noise_logit"][i])
				check("noise prob", float64(o.NoiseProb), scalars["noise_prob"][i])
				check("log length", float64(o.LogLength), scalars["log_length"][i])
				check("log length var", float64(o.LogLengthVar), scalars["log_length_var"][i])
				for j, v := range vectors["class_prob"][i] {
					check("class "+m.Classes[j], float64(o.Classes[j]), v)
				}
				for j, v := range vectors["embedding"][i] {
					check("embedding", float64(o.Embedding[j]), v)
				}
			}
		})
	}
}

func TestDefault(t *testing.T) {
	m := Default()
	if m.Name != models.Default || len(m.Version) != len(m.Name)+13 {
		t.Fatalf("default model %q, version %q", m.Name, m.Version)
	}
	o := m.Run(make([]float32, m.ChipLen), make([]float32, m.SideLen))
	var s, e float64
	for _, v := range o.Classes {
		s += float64(v)
	}
	for _, v := range o.Embedding {
		e += float64(v) * float64(v)
	}
	if math.Abs(s-1) > 1e-5 || math.Abs(e-1) > 1e-5 || o.LogLengthVar <= 0 || o.NoiseProb < 0 || o.NoiseProb > 1 {
		t.Fatalf("outputs out of range: %+v", o)
	}
	if p := o.NoiseProbAt(1); math.Abs(p-float64(o.NoiseProb)) > 1e-6 {
		t.Fatalf("at even odds %g, want %g", p, o.NoiseProb)
	}
	if o.NoiseProbAt(10) <= o.NoiseProbAt(0.1) {
		t.Fatal("more noise should make noise likelier")
	}
}

func TestBadFiles(t *testing.T) {
	b, err := models.Get(models.Default)
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string][]byte{
		"empty":     nil,
		"no magic":  append([]byte("HRRNN2\n"), b[7:]...),
		"truncated": b[:len(b)-8],
		"header":    b[:20],
	} {
		if _, err := Load(f); err == nil {
			t.Errorf("%s: loaded", name)
		}
	}
}

// TestConv checks the convolution with stride and padding against a plain sum.
func TestConv(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, c := range []struct{ in, out, k, stride, pad, bins int }{{1, 3, 5, 1, 2, 17}, {2, 4, 3, 2, 1, 16}, {3, 2, 4, 3, 0, 20}, {2, 2, 7, 2, 3, 9}} {
		l := &layer{kind: opConv, in: c.in, out: c.out, k: c.k, stride: c.stride, pad: c.pad}
		l.w = make([]float32, c.out*c.in*c.k)
		l.b = make([]float32, c.out)
		x := make([]float32, c.in*c.bins)
		for i := range l.w {
			l.w[i] = float32(r.NormFloat64())
		}
		for i := range l.b {
			l.b[i] = float32(r.NormFloat64())
		}
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		n := (c.bins+2*c.pad-c.k)/c.stride + 1
		y := make([]float32, c.out*n)
		if got := conv1d(x, y, c.in, c.bins, l); got != n {
			t.Fatalf("%+v: %d bins, want %d", c, got, n)
		}
		for o := range c.out {
			for tt := range n {
				s := float64(l.b[o])
				for ci := range c.in {
					for j := range c.k {
						if p := tt*c.stride - c.pad + j; p >= 0 && p < c.bins {
							s += float64(l.w[(o*c.in+ci)*c.k+j]) * float64(x[ci*c.bins+p])
						}
					}
				}
				if math.Abs(s-float64(y[o*n+tt])) > 1e-5 {
					t.Fatalf("%+v: out %d bin %d: %g, want %g", c, o, tt, y[o*n+tt], s)
				}
			}
		}
	}
}

func TestAspectInputs(t *testing.T) {
	// Radar due east of a ship heading north: broadside.
	a := AspectInputs(90, 0, 10*math.Pi/180, true)
	if math.Abs(float64(a[0])) > 1e-6 || math.Abs(float64(a[1])-1) > 1e-6 || math.Abs(float64(a[2])-10.0/90) > 1e-6 || a[3] != 1 {
		t.Fatalf("broadside: %v", a)
	}
	if a := AspectInputs(90, 0, 0, false); a != [4]float32{0, 0, 1, 0} {
		t.Fatalf("unknown: %v", a)
	}
}

func BenchmarkRun(b *testing.B) {
	for _, name := range models.Names() {
		b.Run(name, func(b *testing.B) {
			m, err := Named(name)
			if err != nil {
				b.Fatal(err)
			}
			r := rand.New(rand.NewPCG(3, 4))
			chip := make([]float32, m.ChipLen)
			for i := range chip {
				chip[i] = float32(r.NormFloat64())
			}
			side := make([]float32, m.SideLen)
			var o Output
			b.ReportAllocs()
			for b.Loop() {
				m.RunInto(chip, side, &o)
			}
		})
	}
}
