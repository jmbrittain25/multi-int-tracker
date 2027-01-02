package mht

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// noisy is ships in a sea with k false detections in every look, spread over
// a circle of 15 km around the middle of the ships, as the tracker takes a
// look to be.
func noisy(seed uint64, k int) *scene {
	s := newScene(seed)
	xs := ships(12, s)
	for _, x := range xs { // all within the circle of noise
		x.lon, x.lat = 27+0.1*(x.lon-27), 33.5+0.1*(x.lat-33.5)
		x.speed /= 3
	}
	for t := 0.0; t < 7200; t += 60 {
		s.look(xs, t, 0.8)
		dwell := fmt.Sprintf("D-%d", int(t*1000))
		for range k {
			r, a := 15e3*math.Sqrt(s.r.Float64()), 2*math.Pi*s.r.Float64()
			lon, lat := geo.Step(27, 33.5, r*math.Sin(a), r*math.Cos(a))
			s.n++
			h := feed.Header{ID: fmt.Sprintf("mti-%07d", s.n), Feed: feed.MTI, Collected: at(t), Available: at(t + s.delay()), Sensor: "TEST"}
			s.truth[h.ID] = ""
			d := &feed.Detection{Header: h, Mode: "maritime", Dwell: dwell, RateSigma: 0.3, RCS: 10, RCSSigma: 1, Grazing: 40}
			plon, plat := geo.Step(lon, lat, -3e5, 4e5)
			d.Platform.Pos = geo.ToECEF(plon, plat, 5e5)
			d.Position = feed.FromENU(lon, lat, 0, geo.Cov3{60 * 60, 15 * 60, 0, 40 * 40, 0, 9})
			d.RangeRate = (0.5 + 44.5*s.r.Float64()) * float64(1-2*s.r.IntN(2))
			d.Range = geo.ToECEF(lon, lat, 0).Sub(d.Platform.Pos).Norm()
			d.LookBearing = geo.Bearing(lon, lat, plon, plat) / geo.Deg
			s.items = append(s.items, d)
		}
	}
	order(s.items)
	return s
}

// noiseTracks counts the tracks that most of whose detections are noise.
func (s *scene) noiseTracks(of map[string]string) (bad, all int) {
	n := map[string][2]int{}
	for d, tk := range of {
		c := n[tk]
		if s.truth[d] == "" {
			c[0]++
		} else {
			c[1]++
		}
		n[tk] = c
	}
	for _, c := range n {
		if c[0] > c[1] {
			bad++
		}
	}
	return bad, len(n)
}

// Learned, the density of false alarms comes near what the looks have, and
// the tracker makes fewer tracks of noise than with the density of the base
// run.
func TestLearnClutter(t *testing.T) {
	s := noisy(3, 10)
	var last Load
	fixed, learn := mhtOf(t, Config{}), mhtOf(t, Config{LearnClutter: true})
	learn.Sample = func(l Load) { last = l }
	bad0, all0 := s.noiseTracks(final(t, run(fixed, s.items)))
	bad1, all1 := s.noiseTracks(final(t, run(learn, s.items)))
	got := last.Clutter["maritime"]
	t.Logf("fixed: %d of %d tracks are noise; learned: %d of %d, with %.2f false alarms a look (10 made)", bad0, all0, bad1, all1, got)
	if got < 7 || got > 15 {
		t.Errorf("learned %.2f false alarms a look, where there are 10 and some new ships", got)
	}
	if bad1 >= bad0 || bad0 == 0 {
		t.Errorf("learning the density should make fewer tracks of noise: %d against %d", bad1, bad0)
	}
	if !strings.Contains(learn.cfg.String(), "learn_clutter") || strings.Contains(fixed.cfg.String(), "clutter") {
		t.Errorf("the settings do not say how clutter is known: %q, %q", learn.cfg.String(), fixed.cfg.String())
	}
	x3 := mhtOf(t, Config{Clutter: 3})
	if l := x3.clutterNow()["maritime"]; math.Abs(l-3*0.006) > 1e-9 {
		t.Errorf("three times the base density is %g false alarms a look", l)
	}
}

// A gate's ratio keeps tracks of noise from confirming, and costs true tracks
// nothing; it does not change which track takes a detection.
func TestNoiseRatio(t *testing.T) {
	s := noisy(4, 10)
	ratio := func(d *feed.Detection) float64 {
		if s.truth[d.ID] == "" {
			return -3
		}
		return 1
	}
	plain, gated := mhtOf(t, Config{}), mhtOf(t, Config{Noise: ratio})
	of0, of1 := final(t, run(plain, s.items)), final(t, run(gated, s.items))
	bad0, all0 := s.noiseTracks(of0)
	bad1, all1 := s.noiseTracks(of1)
	truth0, truth1 := 0, 0
	for d := range of0 {
		if s.truth[d] != "" {
			truth0++
		}
	}
	for d := range of1 {
		if s.truth[d] != "" {
			truth1++
		}
	}
	t.Logf("without the ratio %d of %d tracks are noise, with it %d of %d; true detections in tracks %d and %d", bad0, all0, bad1, all1, truth0, truth1)
	if bad1 >= bad0 || bad0 == 0 {
		t.Errorf("the ratio should keep tracks of noise from confirming: %d against %d", bad1, bad0)
	}
	if float64(truth1) < 0.98*float64(truth0) {
		t.Errorf("the ratio lost true detections: %d against %d", truth1, truth0)
	}
	st := gated.Stats
	if st.Problems == 0 || st.Assignments < st.Problems {
		t.Errorf("Murty's work is not counted: %d problems, %d assignments", st.Problems, st.Assignments)
	}
}

// Sample hears what the tracker holds, and Most keeps the largest of it.
func TestLoadSamples(t *testing.T) {
	s := noisy(5, 5)
	tr := mhtOf(t, Config{})
	var ls []Load
	tr.Sample = func(l Load) { ls = append(ls, l) }
	run(tr, s.items)
	if len(ls) < 100 {
		t.Fatalf("%d samples in two hours", len(ls))
	}
	most := 0
	for _, l := range ls {
		most = max(most, l.Leaves)
		if l.Leaves < l.Trees || l.Hypotheses < l.Clusters || l.Largest > l.Trees {
			t.Fatalf("a sample that does not add up: %+v", l)
		}
	}
	if most == 0 || tr.Stats.Most.Leaves != most {
		t.Errorf("most leaves %d, Stats says %d", most, tr.Stats.Most.Leaves)
	}
}

// The clutter map learns where false alarms come again and again.
func TestClutterMap(t *testing.T) {
	s := noisy(6, 3)
	// A spot that gives two false detections in every look, at any speed, as
	// a wind turbine does. (A spot whose speeds make a track is not learned: the
	// tracker calls its detections true.)
	for i := range 240 {
		tt := float64(i/2) * 60
		s.n++
		h := feed.Header{ID: fmt.Sprintf("mti-s%06d", i), Feed: feed.MTI, Collected: at(tt), Available: at(tt + 3.5), Sensor: "TEST"}
		s.truth[h.ID] = ""
		lon, lat := geo.Step(27.03, 33.52, 30*s.r.NormFloat64(), 30*s.r.NormFloat64())
		d := &feed.Detection{Header: h, Mode: "maritime", Dwell: fmt.Sprintf("D-%d", int(tt*1000)), RateSigma: 0.3, RCS: 10, RCSSigma: 1, Grazing: 40}
		plon, plat := geo.Step(lon, lat, -3e5, 4e5)
		d.Platform.Pos = geo.ToECEF(plon, plat, 5e5)
		d.Position = feed.FromENU(lon, lat, 0, geo.Cov3{60 * 60, 15 * 60, 0, 40 * 40, 0, 9})
		d.RangeRate = (0.5 + 44.5*s.r.Float64()) * float64(1-2*s.r.IntN(2))
		d.Range = geo.ToECEF(lon, lat, 0).Sub(d.Platform.Pos).Norm()
		s.items = append(s.items, d)
	}
	order(s.items)
	tr := mhtOf(t, Config{LearnClutter: true, ClutterMap: true})
	run(tr, s.items)
	spot := tr.clutter.local("maritime", 27.03, 33.52, tr.now)
	away := tr.clutter.local("maritime", 26.9, 33.45, tr.now)
	t.Logf("log of the local density over the mode's: %.2f at the spot, %.2f away from it; %d cells", spot, away, len(tr.clutter.cells))
	if spot < math.Log(3) || away > spot-1 {
		t.Errorf("the map does not know the spot: %.2f there, %.2f away", spot, away)
	}
	if !strings.Contains(tr.cfg.String(), "clutter_map") {
		t.Error("the settings do not name the map")
	}
}
