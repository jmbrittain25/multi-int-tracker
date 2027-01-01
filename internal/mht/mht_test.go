package mht

import (
	"fmt"
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

func ships(n int, s *scene) []*thing {
	var o []*thing
	for i := range n {
		o = append(o, &thing{name: fmt.Sprint("s", i), mode: "maritime", lon: 26.5 + s.r.Float64(), lat: 33 + s.r.Float64(), speed: 5 + 5*s.r.Float64(), course: s.r.Float64() * 2 * math.Pi})
	}
	return o
}

// Ships far apart: one track each, nothing withdrawn, every detection used.
func TestApart(t *testing.T) {
	s := newScene(1)
	xs := ships(20, s)
	s.play(xs, 0, 3600, 300, 0.9)
	order(s.items)
	tr := mhtOf(t, Config{})
	ps := run(tr, s.items)
	of := final(t, ps)
	wrong, given, tracks := s.judge(of)
	t.Logf("points %d, given %d of %d, wrong %d, stats %+v", len(ps), given, len(s.items), wrong, tr.Stats)
	for _, x := range xs {
		if tracks[x.name] != 1 {
			t.Errorf("%s has %d tracks", x.name, tracks[x.name])
		}
	}
	if wrong > 0 || given < len(s.items)-2*len(xs) {
		t.Errorf("%d of %d detections given, %d wrongly", given, len(s.items), wrong)
	}
	for _, p := range ps {
		if len(p.Withdrawn) > 0 {
			t.Errorf("%s withdraws %v", p.File, p.Withdrawn)
		}
	}
}

// crossings puts pairs of things on courses that cross, far from other pairs.
func crossings(s *scene, pairs int, mode string, speed, angle, born, revisit float64) []*thing {
	var o []*thing
	for i := range pairs {
		lon, lat := 26+float64(i%10)*0.3, 33+float64(i/10)*0.3
		if mode == "ground" { // in the desert
			lon, lat = 25+float64(i%10)*0.3, 28.5+float64(i/10)*0.3
		}
		c := s.r.Float64() * 2 * math.Pi
		meet := born + 3*revisit // when they meet: at a look
		for k, a := range []float64{c - angle/2, c + angle/2} {
			v := speed * (1 + 0.1*s.r.NormFloat64())
			x := &thing{name: fmt.Sprint("p", i, "-", k), mode: mode, speed: v, course: a}
			// Start where it is meet seconds before the crossing.
			x.lon, x.lat = geo.Step(lon, lat, -v*meet*math.Sin(a), -v*meet*math.Cos(a))
			x.from = born
			o = append(o, x)
		}
	}
	return o
}

func TestCrossing(t *testing.T) {
	for _, c := range []struct {
		mode                  string
		speed, angle, revisit float64
	}{{"maritime", 8, 20, 300}, {"maritime", 8, 45, 300}, {"ground", 15, 20, 240}, {"ground", 15, 45, 240}} {
		angle := c.angle
		s := newScene(2)
		xs := crossings(s, 40, c.mode, c.speed, angle*geo.Deg, 0, c.revisit)
		s.play(xs, 0, 4000, c.revisit, 0.95)
		order(s.items)
		var wrong [2]int
		for k, e := range []engine{gnn(), mhtOf(t, Config{})} {
			ps := run(e, s.items)
			w, given, tracks := s.judge(final(t, ps))
			many := 0
			for _, n := range tracks {
				many += n - 1
			}
			wrong[k] = w
			t.Logf("%s %2.0f° %s: %d of %d given, %d to a track of another thing, %d tracks more than things", c.mode, angle, []string{"gnn", "mht"}[k], given, len(s.items), w, many)
			if tr, ok := e.(*Tracker); ok {
				t.Logf("   withdrawn %d, dropped by a change of mind %d", tr.Stats.Withdrawn, tr.Stats.MindDrops)
			}
		}
	}
}

// A ship is no longer seen, and another one appears where it would be, with
// the same speed towards the radar: at first the old track takes it, as the
// basic tracker does for good. The next looks show that it went elsewhere,
// and the MHT changes its mind.
func TestChangesMind(t *testing.T) {
	s, xs := takeover()
	g, _, _ := s.judge(final(t, run(gnn(), s.items)))
	tr := mhtOf(t, Config{})
	ps := run(tr, s.items)
	m, given, tracks := s.judge(final(t, ps))
	t.Logf("wrong: gnn %d, mht %d; mht withdrew %d", g, m, tr.Stats.Withdrawn)
	if g < 20 || m > 0 || given != len(s.items) || tr.Stats.Withdrawn < 20 {
		t.Errorf("gnn should be wrong, the mht right after changing its mind")
	}
	for _, x := range xs {
		if tracks[x.name] != 1 {
			t.Errorf("%s has %d tracks", x.name, tracks[x.name])
		}
	}
}

// takeover is the scene of TestChangesMind.
func takeover() (*scene, []*thing) {
	s := newScene(3)
	var xs []*thing
	sight := math.Atan2(3, -4)
	for i := range 20 {
		lon, lat := 26+float64(i%5)*0.4, 33+float64(i/5)*0.4
		x := &thing{name: fmt.Sprint("x", i), mode: "maritime", lon: lon, lat: lat, speed: 8, course: math.Pi / 2, until: 1500}
		px, py := geo.Step(lon, lat, 8*1800+1000, 0)
		c := 2*sight - math.Pi/2
		y := &thing{name: fmt.Sprint("y", i), mode: "maritime", speed: 8, course: c, from: 1800}
		y.lon, y.lat = geo.Step(px, py, -8*1800*math.Sin(c), -8*1800*math.Cos(c))
		xs = append(xs, x, y)
	}
	s.play(xs, 0, 4800, 300, 1)
	order(s.items)
	return s, xs
}

// counting is a feature state that knows what made each detection, as a
// perfect library would; it counts its copies.
type counting struct {
	truth  map[string]string
	of     string
	clones *int
}

func (c *counting) New() feedtracker.FeatureState { return &counting{truth: c.truth, clones: c.clones} }
func (c *counting) Compare(d *feed.Detection, _, _ float64) float64 {
	if c.of == c.truth[d.ID] {
		return 10
	}
	return -10
}
func (c *counting) Take(d *feed.Detection, _, _ float64)   { c.of = c.truth[d.ID] }
func (c *counting) Alike(feedtracker.FeatureState) float64 { return 0 }
func (c *counting) Join(feedtracker.FeatureState)          {}
func (c *counting) Say() ([]feed.Guess, float64, float64)  { return nil, 0, 0 }
func (c *counting) Clone() feedtracker.FeatureState {
	*c.clones++
	o := *c
	return &o
}

// plain can not be copied.
type plain struct{ feedtracker.FeatureState }

func (p *plain) New() feedtracker.FeatureState { return p }

// Features join the score and live in every leaf: features that tell things
// apart spare the MHT its change of mind. States that can not be copied are
// refused.
func TestFeatureHooks(t *testing.T) {
	s, _ := takeover()
	clones := 0
	tr := mhtOf(t, Config{Features: &counting{truth: s.truth, clones: &clones}})
	m, given, _ := s.judge(final(t, run(tr, s.items)))
	t.Logf("with features: wrong %d of %d, withdrawn %d, copies %d", m, given, tr.Stats.Withdrawn, clones)
	if m > 0 || tr.Stats.Withdrawn > 0 || clones == 0 {
		t.Errorf("features should decide at once")
	}
	scored := mhtOf(t, Config{Scorer: func(track string, d *feed.Detection, _, _ float64) float64 {
		if s.truth["mti-"+track[1:]] == s.truth[d.ID] {
			return 10
		}
		return -10
	}})
	m, _, _ = s.judge(final(t, run(scored, s.items)))
	if m > 0 || scored.Stats.Withdrawn > 0 {
		t.Errorf("with a scorer: wrong %d, withdrawn %d", m, scored.Stats.Withdrawn)
	}
	if _, err := New(Config{Features: &plain{}}); err == nil {
		t.Error("feature states without Clone must be refused")
	}
}
