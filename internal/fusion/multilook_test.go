package fusion

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
	_ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi/multitest"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// sayso is a reader of many looks that says what Extra tells it to.
type sayso struct{}

func (sayso) Name() string { return "sayso" }
func (sayso) Summarize(looks []multi.Look) multi.Summary {
	s := multi.Empty(len(looks))
	s.NoiseProb = make([]float64, len(looks))
	return s
}
func (sayso) Same(a, b *multi.Summary) float64 {
	if a.Extra["id"] == b.Extra["id"] {
		return 5
	}
	return -12
}

func init() { multi.Register("sayso", func() multi.Extractor { return sayso{} }) }

func TestSetEvidenceClassOnly(t *testing.T) {
	s := multi.Empty(3)
	s.ClassLL = make([]float64, len(class.All))
	for i := range s.ClassLL {
		s.ClassLL[i] = -20
	}
	s.ClassLL[4] = 0
	b := setEvidence(&s).Beliefs(Prior())
	if b.Class[4] < 0.97 { // "other" keeps a little
		t.Errorf("the class that the set likes has %.3f", b.Class[4])
	}
}

func TestSetEvidenceSizeWithinClass(t *testing.T) {
	// With a class likelihood, the length moves only the size within a class: the
	// marginal of each class stays what ClassLL says.
	s := multi.Empty(3)
	s.ClassLL = make([]float64, len(class.All))
	for i := range s.ClassLL {
		s.ClassLL[i] = -float64(i) / 10
	}
	s.Length, s.LengthSigma = 40, 4
	e := setEvidence(&s)
	k := len(scales)
	for c := range class.All {
		m := math.Inf(-1)
		for j := range k {
			m = addLog(m, logPrior[c*k+j]+e[c*k+j])
		}
		was := math.Inf(-1)
		for j := range k {
			was = addLog(was, logPrior[c*k+j])
		}
		if d := m - was - s.ClassLL[c]; math.Abs(d) > 1e-6 {
			t.Fatalf("class %s: the length changed its likelihood by %.3g", class.All[c].ID, d)
		}
	}
	// Without it, the length says which classes are that long.
	s.ClassLL = nil
	b := setEvidence(&s).Beliefs(Prior())
	if math.Abs(b.Length-40) > 6 {
		t.Errorf("a length of 40 m was taken for %.1f m", b.Length)
	}
	if setEvidence(&multi.Summary{Length: math.NaN(), Width: math.NaN()}) != nil {
		t.Error("a summary that says nothing gave evidence")
	}
}

func TestMixOdds(t *testing.T) {
	if p := mixOdds(0.1, 0.9, 0); math.Abs(p-0.1) > 1e-9 {
		t.Error("share 0 is not the first", p)
	}
	if p := mixOdds(0.1, 0.9, 1); math.Abs(p-0.9) > 1e-9 {
		t.Error("share 1 is not the second", p)
	}
	if p := mixOdds(0.1, 0.9, 0.5); math.Abs(p-0.5) > 1e-9 {
		t.Error("half of opposite odds is not even", p)
	}
}

// looked is a piece of n looks at a thing of so many bins, heading north.
func looked(id string, n, bins int) *Piece {
	p := &Piece{ID: id, Track: id, Kind: wire.Maritime, Speed: 5}
	for i := range n {
		d := sized(10, float64(30*i), bins)
		d.ID = fmt.Sprintf("%s-%d", id, i)
		h := &Hit{ID: d.ID, raw: d, Mode: wire.Maritime, Water: 1, bogus: 0.02}
		p.Hits = append(p.Hits, h)
		k := Kin{T: float64(60 * i), VN: 5}
		k.P[0][0], k.P[1][1], k.P[2][2], k.P[3][3] = 400, 400, 0.25, 0.25
		p.Path = append(p.Path, k)
	}
	return p
}

func TestSetIsReadOnceForTheSameLooks(t *testing.T) {
	m, err := newMultiLook("stub", Untrained())
	if err != nil {
		t.Fatal(err)
	}
	var c multiCost
	p := looked("a", 6, 12)
	p.weigh(Physics(), DefaultTune, m, &c)
	if p.set == nil || c.sets.Load() != 1 {
		t.Fatal("the looks were not read")
	}
	if math.IsNaN(p.set.Sum.Length) || p.set.ev == nil {
		t.Fatal("the stub said nothing of the length")
	}
	p.weigh(Physics(), DefaultTune, m, &c)
	if c.sets.Load() != 1 {
		t.Error("the same looks were read again")
	}
	q := looked("a", 7, 12)
	p.Hits, p.Path = q.Hits, q.Path
	p.weigh(Physics(), DefaultTune, m, &c)
	if c.sets.Load() != 2 {
		t.Error("a new look did not make a new summary")
	}
	// The evidence of the looks is a mix: half of each at the default weights.
	want := NewEvidence()
	want.Add(p.lib, 1-m.W.Class)
	want.Add(p.set.ev, m.W.Class)
	for i := range want {
		if math.Abs(want[i]-p.Looks[i]) > 1e-9 {
			t.Fatal("the evidence of the looks is not the mix")
		}
	}
}

func TestNoiseLeavesThePiece(t *testing.T) {
	m, _ := newMultiLook("stub", Untrained()) // half of the log odds from the set
	p := looked("a", 6, 12)
	quiet := sized(10, 0, 12)
	for i := range quiet.HRR.Profile {
		quiet.HRR.Profile[i] = -30 // no strong bin
	}
	quiet.ID = p.Hits[5].ID
	p.Hits[5].raw = quiet
	p.Hits[5].bogus = 0.99 // the gate is sure too; the set (0.85) alone would not drop it
	p.Hits[0].bogus = 0.6  // the gate errs, and the set sees better
	var c multiCost
	p.weigh(Physics(), DefaultTune, m, &c)
	if h := p.Hits[5]; !h.judged || h.FalseProb() < dropNoise {
		t.Fatalf("a look with nothing in it is a false alarm with %.2f", h.FalseProb())
	}
	if p.Hits[1].FalseProb() > 0.1 || p.Hits[0].FalseProb() > 0.5 {
		t.Errorf("clear looks are false alarms with %.2f and %.2f", p.Hits[0].FalseProb(), p.Hits[1].FalseProb())
	}
	n := 0
	for _, s := range p.Sides {
		n += s.N
	}
	if n != 5 {
		t.Errorf("%d looks weigh in, not the 5 that are not noise", n)
	}
	e := &Engine{}
	e.revise(p)
	v := e.Revised()
	if len(v) != 1 || v[0].ID != p.Hits[0].ID || len(v[0].Flags) != 1 {
		t.Fatalf("revised verdicts %+v", v)
	}
	e.revise(p)
	if len(e.Revised()) != 0 {
		t.Error("a verdict was sayso twice")
	}
}

func TestSetKeepsApart(t *testing.T) {
	// Two sightings that fit by their motion are joined, unless the sets say
	// that they are two things; the same sets with no weight change nothing.
	for _, c := range []struct {
		same  float64
		a, b  float64
		joins bool
	}{{0, 1, 2, true}, {1, 1, 2, false}, {1, 1, 1, true}} {
		l := Trained()
		l.Multi = map[string]MultiWeights{"sayso": {Same: c.same}}
		m, err := newMultiLook("sayso", l)
		if err != nil {
			t.Fatal(err)
		}
		g := NewGraph(l, Uses{true, true, true, true})
		g.ml = m
		a, b := seen("a", 25, 33.5, 7, 3, 10000, 12000, 180), seen("b", 25, 33.5, 7, 3, 13000, 15000, 185)
		for i, n := range []*Node{a, b} {
			s := multi.Empty(3)
			s.Extra = map[string]float64{"id": []float64{c.a, c.b}[i]}
			n.Piece = &Piece{ID: n.ID, set: &setOf{key: uint64(i + 1), Sum: s}}
		}
		settleAll(g, append(scene(g), a, b), nil)
		if (a.ent == b.ent) != c.joins {
			t.Errorf("weight %.0f, sets %v and %v: joined %v", c.same, c.a, c.b, a.ent == b.ent)
		}
		if c.same > 0 && g.mlCost.joins.Load() == 0 {
			t.Error("the join term was never asked for")
		}
		if g.mlCost.compared.Load() > 4 {
			t.Errorf("Same was called %d times for one pair", g.mlCost.compared.Load())
		}
	}
}

func TestEntityReadsItsPiecesTogether(t *testing.T) {
	m, _ := newMultiLook("stub", Untrained())
	e := newEngine(DefaultConfig(), Untrained(), Physics(), m)
	g := e.Graph
	var nodes []*Node
	for _, id := range []string{"a", "b"} {
		p := looked(id, 6, 12)
		p.weigh(Physics(), DefaultTune, m, &g.mlCost)
		if len(p.set.kept) == 0 {
			t.Fatal("no look was kept")
		}
		p.release() // the profiles go; the kept looks stay
		nodes = append(nodes, &Node{ID: id, Piece: p, Ev: p.Ev, own: p.Ev})
	}
	x := g.alone(nodes, nil)
	plain := NewEvidence()
	for _, n := range nodes {
		plain.Add(n.Ev, 1)
	}
	e.readEntities()
	if x.looks == nil || x.looks.Sum.N != len(nodes[0].Piece.set.kept)+len(nodes[1].Piece.set.kept) {
		t.Fatal("the entity did not read the kept looks of its pieces")
	}
	want := slices.Clone(plain)
	want.Add(x.looks.ev, m.W.Class)
	for _, n := range nodes {
		want.Add(n.Piece.set.ev, -m.W.Class)
	}
	got := g.Evidence(x)
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			t.Fatal("the entity's set does not stand in place of those of its pieces")
		}
	}
	e.readEntities()
	if g.mlCost.entities.Load() != 1 {
		t.Error("an entity that did not change was read again")
	}
	x.Nodes = x.Nodes[:1] // one piece alone: its own set says it all
	if d := g.entityEvidence(x); d != nil {
		t.Error("a stale reading of the entity was used")
	}
}

func TestFitLogistic(t *testing.T) {
	// Log odds twice what they should be, and off by one: the fit finds both.
	var x []float64
	var y []bool
	for i := range 4000 {
		z := float64(i%200)/20 - 5 // the true log odds
		p := 1 / (1 + math.Exp(-z))
		x = append(x, 2*z-1)
		y = append(y, float64((i*7919)%1000)/1000 < p)
	}
	a, b, _ := fitLogistic(x, y)
	if math.Abs(a-0.5) > 0.08 || math.Abs(b-0.5) > 0.2 {
		t.Errorf("scale %.2f and bias %.2f, not 0.5 and 0.5", a, b)
	}
}

func TestFitLogisticWithSureMistakes(t *testing.T) {
	// A gate that is sure and wrong now and then: the fit must not run away.
	var x []float64
	var y []bool
	for i := range 20000 {
		switch {
		case i%20 == 0:
			x, y = append(x, 9.2), append(y, false)
		case i%20 == 1:
			x, y = append(x, -9.2), append(y, true)
		default:
			z := float64(i%200)/20 - 7
			x, y = append(x, z), append(y, float64((i*7919)%1000)/1000 < 1/(1+math.Exp(-z)))
		}
	}
	a, b, ll := fitLogistic(x, y)
	if a >= 1 || a <= 0.02 || math.Abs(b) > 3 {
		t.Errorf("scale %.2f and bias %.2f", a, b)
	}
	base := 0.0
	for i := range x {
		p := 1 / (1 + math.Exp(-x[i]))
		if !y[i] {
			p = 1 - p
		}
		base += math.Log(max(p, 1e-6))
	}
	if base /= float64(len(x)); ll < base {
		t.Errorf("the fit (%.4f) is worse than no fit (%.4f)", ll, base)
	}
}

func TestHitsWithoutLooksAreOnTheSameScale(t *testing.T) {
	// A hit with no profile is judged by the gate alone, set right by the same
	// scale and bias as the hits that the set read.
	l := Untrained()
	l.Multi = map[string]MultiWeights{"stub": {Class: 0.5, Noise: 0.5, NoiseScale: 0.4, NoiseBias: 0.5}}
	m, err := newMultiLook("stub", l)
	if err != nil {
		t.Fatal(err)
	}
	p := looked("a", 6, 12)
	p.Hits[2].raw = nil // its profile was let go: no set reads it
	p.Hits[2].bogus = 0.9
	var c multiCost
	p.weigh(Physics(), DefaultTune, m, &c)
	h := p.Hits[2]
	want := m.W.falseProb(0.9, 0.9)
	if !h.judged || math.Abs(h.FalseProb()-want) > 1e-12 {
		t.Fatalf("a hit no set read is a false alarm with %.3f, not %.3f", h.FalseProb(), want)
	}
	if want > 0.85 {
		t.Fatalf("the scale did not set the gate right: %.3f", want)
	}
}
