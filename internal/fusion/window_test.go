package fusion

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// As the fusion grows sure that something is a large ship, the settings of
// large ships take over: here a short horizon keeps apart what the global one
// would join.
func TestClassSettingsTakeOver(t *testing.T) {
	for _, short := range []bool{false, true} {
		g := NewGraph(Trained(), Uses{true, true, true, true})
		s := DefaultSettings()
		if short {
			var err error
			s, err = ParseSettings([]byte(`{"types": {"large_ships": {"horizon": "10m", "confidence": 0.6}}}`))
			if err != nil {
				t.Fatal(err)
			}
		}
		g.Configure(s)
		a, b := seen("a", 25, 33.5, 7, 3, 10000, 12000, 240), seen("b", 25, 33.5, 7, 3, 13000, 15000, 240)
		ns := append(scene(g), a, b)
		for _, n := range ns {
			g.Add(n)
		}
		g.Resettle()
		g.Connect(ns)
		r := rand.New(rand.NewPCG(2, 2))
		for i := range 23 {
			g.Sweep(ns, nil, float64(i%2*min(1, 20-i)), r, false)
		}
		want := "global"
		if short {
			want = "type:large_ships"
		}
		if a.set.Level != want || (a.ent == b.ent) == short {
			t.Errorf("short horizon %v: level %s, joined %v", short, a.set.Level, a.ent == b.ent)
		}
	}
}

// What can no longer be joined leaves the working set; an address that comes
// back gets the ID it had.
func TestWindowSlides(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Settings = DefaultSettings()
	cfg.Settings.Global.Horizon = ptr(Duration(3600))
	cfg.Settings.Window.Late = 1800
	cfg.Settings.Learn.Off = true
	e := NewEngine(cfg, Trained(), Physics())
	g := e.Graph
	g.Archive()
	a, b := seen("a", 25, 33.5, 7, 3, 1000, 2000, 180), seen("b", 25, 33.5, 7, 3, 2300, 3000, 180)
	c := seen("c", 26, 33.5, 7, 3, 9000, 10000, 180)
	ns := append(scene(g), a, b, c)
	settleAll(g, ns, nil)
	s := g.Report("AIS:1", "r1", wire.Maritime, []Kin{a.A, b.A}, SizeEvidence(180, 5, 0.05))
	g.Match(s, g.Nodes)
	r := rand.New(rand.NewPCG(3, 3))
	for i := range 20 {
		g.Sweep(ns, []*Stream{s}, float64((i+1)%2*min(1, 18-i)), r, false)
	}
	if a.ent != s.ent {
		f := g.fit(a, s)
		t.Fatalf("the report did not join its stretch: fits %d, a with stream %v, b %v, fit %+v, near %v", len(s.fitting), a.ent.Stream != nil, b.ent == a.ent, *f, g.near(a, s))
	}
	id := s.ent.ID
	e.now = 3000 + 3600 + 1800 + 1 // a and b are past their horizon and the lateness
	e.slide()
	if slices.Contains(g.Nodes, a) || slices.Contains(g.Nodes, b) || !slices.Contains(g.Nodes, c) {
		t.Fatal("the window took out the wrong nodes")
	}
	if g.Entities[a.ent] || g.Streams["AIS:1"] != nil || g.Asleep()["AIS:1"] == nil {
		t.Fatal("the entity of the address did not go to sleep")
	}
	for _, n := range g.Nodes {
		for _, p := range n.preds {
			if p.from == a || p.from == b {
				t.Fatal("a link to what left stayed")
			}
		}
	}
	if len(g.Dormant()) == 0 {
		t.Fatal("nothing said dormant")
	}
	back := g.Report("AIS:1", "r9", wire.Maritime, []Kin{c.A}, SizeEvidence(180, 5, 0.05))
	if back.ent.ID != id || back.ID != "AIS:1" {
		t.Errorf("the address came back as %s, not %s", back.ent.ID, id)
	}
	n, _, _ := g.Kept()
	g.Restore()
	if m, _, _ := g.Kept(); m != n+2 || !g.Entities[a.ent] {
		t.Errorf("restore gave %d nodes, not %d", m, n+2)
	}
}

// The tuner learns the horizon from return gaps and the threshold from how
// right joins were, and a level with few samples leans on its parent.
func TestTunerLearns(t *testing.T) {
	s := DefaultSettings()
	tu := NewTuner(s, nil)
	add := func(level string, gap float64, n int) {
		k := 0
		for k+1 < len(GapEdges) && GapEdges[k+1] <= gap {
			k++
		}
		tu.tally(level).Gaps[k] += float64(n)
	}
	for _, l := range []string{"global", "domain:maritime"} {
		add(l, 600, 900)
		add(l, 3*3600, 90)
		add(l, 30*3600, 10)
	}
	add("global", 600, 1000) // the ground, with short gaps only
	add("class:tanker", 40*3600, 5)
	judge := func(level string, stated []float64, right []float64) {
		y := tu.tally(level)
		for k := range stated {
			y.Stated[k] += stated[k]
			y.Right[k] += right[k]
			y.Sum[k] += stated[k] * (float64(k) + 0.5) / joinBins
		}
	}
	// Joins are right more often than stated: the threshold may go down.
	judge("global", []float64{500, 100, 100, 100, 100, 100, 100, 100, 100, 1000}, []float64{5, 10, 40, 60, 75, 85, 90, 95, 98, 990})
	tu.State.Span = leastSpan
	tu.derive()
	g, m, c := tu.State.Learned["global"], tu.State.Learned["domain:maritime"], tu.State.Learned["class:tanker"]
	if !(m.Horizon > g.Horizon) || m.Horizon < 3*3600 {
		t.Errorf("horizons: global %.1f h, maritime %.1f h", g.Horizon/3600, m.Horizon/3600)
	}
	if c.Horizon != 0 {
		t.Errorf("five samples learned a horizon of their own: %+v", c)
	}
	if g.Threshold < 0.25 || g.Threshold > 0.35 {
		t.Errorf("threshold %.3f, want where joins are right half the time", g.Threshold)
	}
	if e := s.For(wire.Maritime, nil); e.Level != "domain:maritime" || e.Horizon != m.Horizon || !e.Learned {
		t.Errorf("maritime: %+v", e)
	}
	// Evidence fades with age.
	tu.State.At = 1000
	tu.next = 1
	tu.Run(NewGraph(Trained(), Uses{}), 1000+float64(s.Learn.HalfLife))
	if y := tu.State.Levels["global"]; math.Abs(y.Stated[9]-500) > 1e-6 {
		t.Errorf("after a half life %.1f", y.Stated[9])
	}
}

func TestQuantileAndCrossing(t *testing.T) {
	p := make([]float64, len(GapEdges))
	p[0], p[10] = 0.5, 0.5
	if q := quantile(p, 0.25); q < GapEdges[0] || q > GapEdges[1] {
		t.Error(q)
	}
	if q := quantile(p, 0.99); q < GapEdges[10] || q > GapEdges[11] {
		t.Error(q)
	}
	y := newTally()
	r := []float64{0.1, 0.2, 0.3, 0.25, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99}
	for k := range r {
		y.Stated[k], y.Sum[k] = 10, 10*(float64(k)+0.5)/joinBins
	}
	if x := crossing(y, r, 0.5); x < 0.35 || x > 0.45 {
		t.Error("crossing", x)
	}
}

// What was learned is kept as JSON and gives the same settings in the next run.
func TestTunerStateCarries(t *testing.T) {
	s := DefaultSettings()
	tu := NewTuner(s, nil)
	y := tu.tally("domain:air")
	y.Gaps[5], y.Gaps[12] = 80, 5
	g := tu.tally("global")
	g.Gaps[3], g.Gaps[5], g.Gaps[12] = 300, 80, 5
	for k := range joinBins {
		g.Stated[k], g.Right[k], g.Sum[k] = 50, 5*float64(k)+2, 50*(float64(k)+0.5)/joinBins
	}
	tu.State.Span = leastSpan
	tu.derive()
	b, err := json.Marshal(tu.State)
	if err != nil {
		t.Fatal(err)
	}
	var st SettingsState
	if err := json.Unmarshal(b, &st); err != nil {
		t.Fatal(err)
	}
	s2 := DefaultSettings()
	tu2 := NewTuner(s2, &st)
	if !mapsEqual(tu.State.Learned, tu2.State.Learned) || len(tu2.State.Learned) == 0 {
		t.Fatalf("learned %v, carried %v", tu.State.Learned, tu2.State.Learned)
	}
	if a, b := s.For(wire.Air, nil), s2.For(wire.Air, nil); a != b || !b.Learned {
		t.Errorf("air: %+v and %+v", a, b)
	}
	// A setting made by hand in the next run holds against what was learned.
	s3, _ := ParseSettings([]byte(`{"domains": {"air": {"horizon": "5h"}}}`))
	NewTuner(s3, &st)
	if e := s3.For(wire.Air, nil); e.Horizon != 5*3600 {
		t.Errorf("by hand: %+v", e)
	}
}
