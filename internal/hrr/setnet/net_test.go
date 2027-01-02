package setnet

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// fixtureSet is a set of looks as the nets read them, with what onnxruntime
// gave for it (learned_export.py writes them).
type fixtureSet struct {
	chips, scal [][]float32
	want        [][]float32 // outputs in the order of the ONNX graph
}

func readFixture(t testing.TB, path string) (string, []fixtureSet) {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const head = "setnet-fixture 1\n"
	if !bytes.HasPrefix(b, []byte(head)) {
		t.Fatal("not a fixture")
	}
	r := bufio.NewReader(bytes.NewReader(b[len(head):]))
	line, _ := r.ReadBytes('\n')
	var h struct {
		Kind string `json:"kind"`
		Sets []int  `json:"sets"`
	}
	if err := json.Unmarshal(line, &h); err != nil {
		t.Fatal(err)
	}
	read := func(n int) []float32 {
		o := make([]float32, n)
		if err := binary.Read(r, binary.LittleEndian, o); err != nil {
			t.Fatal(err)
		}
		return o
	}
	var sets []fixtureSet
	for _, n := range h.Sets {
		var s fixtureSet
		for range n {
			s.chips = append(s.chips, read(Channels*Cells))
		}
		for range n {
			s.scal = append(s.scal, read(NScalar))
		}
		if h.Kind == "set" {
			s.want = [][]float32{read(26), read(4), read(embed), read(n)}
		} else {
			s.want = [][]float32{read(26 * n), read(4 * n), read(n)}
		}
		sets = append(sets, s)
	}
	return h.Kind, sets
}

func flat(x [][]float32) []float32 {
	var o []float32
	for _, v := range x {
		o = append(o, v...)
	}
	return o
}

// relDiff is the largest difference over the largest magnitude of want.
func relDiff(got, want []float32) float64 {
	d, m := 0.0, 1e-6
	for i := range want {
		d = max(d, math.Abs(float64(got[i]-want[i])))
		m = max(m, math.Abs(float64(want[i])))
	}
	return d / m
}

func checkFixture(t *testing.T, name, path string) {
	e, ok := multi.Lookup(name)
	if !ok {
		t.Fatalf("%s is not registered", name)
	}
	n := e.(*Extractor).Net()
	kind, sets := readFixture(t, path)
	if kind != n.Kind {
		t.Fatalf("fixture of a %s net for a %s net", kind, n.Kind)
	}
	worst := 0.0
	for i, s := range sets {
		o := n.Forward(s.chips, s.scal)
		var got [][]float32
		if kind == "set" {
			got = [][]float32{o.Logits, o.Reg, o.Embed, o.Noise}
		} else {
			got = [][]float32{flat(o.Looks), flat(o.LReg), o.Noise}
		}
		for j := range got {
			if len(got[j]) != len(s.want[j]) {
				t.Fatalf("set %d output %d: %d numbers, want %d", i, j, len(got[j]), len(s.want[j]))
			}
			worst = max(worst, relDiff(got[j], s.want[j]))
		}
	}
	t.Logf("%s: %d sets, worst relative difference from onnxruntime %.2e", name, len(sets), worst)
	if worst > 1e-4 {
		t.Errorf("%s differs from onnxruntime by %.2e", name, worst)
	}
}

// TestAsONNX checks the Go nets against onnxruntime on the small fixtures, and
// on the 200 sets of seed 7 if SETNET_FIXTURES names their folder.
func TestAsONNX(t *testing.T) {
	for _, name := range []string{"learned", "learned-single"} {
		checkFixture(t, name, "testdata/"+name+"-fixture.bin")
		if dir := os.Getenv("SETNET_FIXTURES"); dir != "" {
			checkFixture(t, name, filepath.Join(dir, name+"-fixture.bin"))
		}
	}
}

func TestSummarize(t *testing.T) {
	cs := readChips(t)
	var looks []multi.Look
	for _, c := range cs[:8] { // real looks of several classes
		if c.Aspect != nil {
			looks = append(looks, c.look())
		}
	}
	for _, name := range []string{"learned", "learned-single"} {
		e, _ := multi.Lookup(name)
		s := e.Summarize(looks[:1])
		if s.N != 1 || len(s.ClassLL) != len(multi.Classes()) || len(s.NoiseProb) != 1 || math.IsNaN(s.Length) || math.IsNaN(s.Width) {
			t.Fatalf("%s: %+v", name, s)
		}
		if name == "learned" && len(s.Embedding) != embed {
			t.Fatalf("%s: embedding of %d", name, len(s.Embedding))
		}
		if e.Summarize(nil).N != 0 {
			t.Fatal("no looks should give an empty summary")
		}
		same := e.Same(&s, &s)
		t.Logf("%s: length %.1f±%.1f width %.1f±%.1f, same as itself %.2f", name, s.Length, s.LengthSigma, s.Width, s.WidthSigma, same)
		if math.IsNaN(same) {
			t.Fatalf("%s: Same is NaN", name)
		}
	}
}

func benchSet(b *testing.B, name string, n int) {
	e, _ := multi.Lookup(name)
	net := e.(*Extractor).Net()
	_, sets := readFixture(b, "testdata/learned-fixture.bin")
	var chips, scal [][]float32
	for len(chips) < n {
		for _, s := range sets {
			chips, scal = append(chips, s.chips...), append(scal, s.scal...)
		}
	}
	chips, scal = chips[:n], scal[:n]
	b.ResetTimer()
	for range b.N {
		net.Forward(chips, scal)
	}
	b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N), "µs/set")
}

func BenchmarkSet8(b *testing.B)     { benchSet(b, "learned", 8) }
func BenchmarkSet32(b *testing.B)    { benchSet(b, "learned", 32) }
func BenchmarkSingle8(b *testing.B)  { benchSet(b, "learned-single", 8) }
func BenchmarkSingle32(b *testing.B) { benchSet(b, "learned-single", 32) }

// BenchmarkChip is the chip and numbers of one look of 128 bins.
func BenchmarkChip(b *testing.B) {
	cs := readChips(b)
	l := cs[0].look()
	for range b.N {
		c, ext := Chip(&l)
		_ = Scalars(&l, ext)
		_ = c
	}
}

// TestSummaryAsPython checks that the sums after the nets (class less the
// prior, sizes, noise, and Same) are those of learned_common.py.
func TestSummaryAsPython(t *testing.T) {
	for _, name := range []string{"learned", "learned-single"} {
		x, _ := multi.Lookup(name)
		e := x.(*Extractor)
		_, sets := readFixture(t, "testdata/"+name+"-fixture.bin")
		b, err := os.ReadFile("testdata/" + name + "-summary.json")
		if err != nil {
			t.Fatal(err)
		}
		var want []struct {
			ClassLL      []float64 `json:"class_ll"`
			LogLength    float64   `json:"log_length"`
			LogLengthVar float64   `json:"log_length_var"`
			LogWidth     float64   `json:"log_width"`
			LogWidthVar  float64   `json:"log_width_var"`
			Noise        []float64 `json:"noise"`
			Embedding    []float64 `json:"embedding"`
			SameNext     *float64  `json:"same_next"`
		}
		if err := json.Unmarshal(b, &want); err != nil {
			t.Fatal(err)
		}
		if len(want) != len(sets) {
			t.Fatalf("%s: %d summaries for %d sets", name, len(want), len(sets))
		}
		sums := make([]multi.Summary, len(sets))
		worst := 0.0
		near := func(got, w float64) {
			worst = max(worst, math.Abs(got-w)/max(1, math.Abs(w)))
		}
		for i, s := range sets {
			sums[i] = e.summarize(s.chips, s.scal)
			g, w := &sums[i], want[i]
			for c := range w.ClassLL {
				near(g.ClassLL[c], w.ClassLL[c])
			}
			near(g.Extra["log_length"], w.LogLength)
			near(g.Extra["log_length_var"], w.LogLengthVar)
			near(g.Extra["log_width"], w.LogWidth)
			near(g.Extra["log_width_var"], w.LogWidthVar)
			for j := range w.Noise {
				near(g.NoiseProb[j], w.Noise[j])
			}
			for j := range w.Embedding {
				near(float64(g.Embedding[j]), w.Embedding[j])
			}
		}
		for i := range len(sets) - 1 {
			near(e.Same(&sums[i], &sums[i+1]), *want[i].SameNext)
		}
		t.Logf("%s: worst difference from python %.2e", name, worst)
		if worst > 1e-4 {
			t.Errorf("%s: summaries differ from python by %.2e", name, worst)
		}
	}
}
