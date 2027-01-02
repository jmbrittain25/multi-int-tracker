package gate

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// fixed says the same of every detection: its RCS, read as a probability.
type fixed struct{}

func (fixed) Name() string                   { return "fixed" }
func (fixed) Prob(d *feed.Detection) float64 { return d.RCS }

func det(p float64) *feed.Detection { return &feed.Detection{RCS: p} }

func TestPolicies(t *testing.T) {
	for _, c := range []struct {
		g       Gate
		p       float64
		keep    bool
		hasLLR  bool
		comment string
	}{
		{Gate{Policy: Drop}, 0.6, false, false, "drop above one half"},
		{Gate{Policy: Drop}, 0.4, true, false, "keep below"},
		{Gate{Policy: Drop, Threshold: 0.9}, 0.6, true, false, "a threshold of its own"},
		{Gate{Policy: Soft}, 0.999, true, true, "soft keeps all"},
		{Gate{Policy: Hybrid}, 0.995, false, false, "hybrid drops the very sure"},
		{Gate{Policy: Hybrid}, 0.9, true, true, "and weighs the rest"},
	} {
		c.g.Scorer = fixed{}
		if err := c.g.Check(); err != nil {
			t.Fatal(err)
		}
		v := c.g.Judge(det(c.p))
		if v.Keep != c.keep || (v.LLR != 0) != c.hasLLR || v.Prob != c.p {
			t.Errorf("%s: %+v", c.comment, v)
		}
	}
	if err := (&Gate{Scorer: fixed{}, Policy: "maybe"}).Check(); err == nil {
		t.Error("an unknown policy passes")
	}
}

// The soft ratio is what the chip says, whatever the share of noise the scorer
// learned at: at its prior, a scorer that says the prior says nothing.
func TestRatio(t *testing.T) {
	for _, prior := range []float64{0.05, 0.5, 0.9} {
		if l := Ratio(prior, prior, 10); math.Abs(l) > 1e-9 {
			t.Errorf("prior %g: the prior itself gives %g", prior, l)
		}
	}
	// p = 0.2 at a prior of one half: noise is a quarter as likely, ln 4.
	if l := Ratio(0.2, 0.5, 10); math.Abs(l-math.Log(4)) > 1e-9 {
		t.Errorf("ratio %g, want ln 4", l)
	}
	if l := Ratio(1, 0.5, 10); l != -10 {
		t.Errorf("certain noise gives %g, not the limit", l)
	}
	if Ratio(0.9, 0.5, 10) >= 0 || Ratio(0.1, 0.5, 10) <= 0 {
		t.Error("the sign is wrong")
	}
}

// The oracle catches and loses the shares asked for, the same ones every time,
// and its soft ratio is exactly that of its two answers.
func TestOracle(t *testing.T) {
	var ds []*feed.Detection
	noise := map[*feed.Detection]bool{}
	for i := range 20000 {
		d := &feed.Detection{Header: feed.Header{ID: fmt.Sprintf("mti-%07d", i)}}
		ds = append(ds, d)
		noise[d] = i%4 == 0
	}
	o := &Oracle{IsNoise: func(d *feed.Detection) bool { return noise[d] }, Catch: 0.9, Lose: 0.05, Seed: 7, Share: 0.25}
	g := Gate{Scorer: o, Policy: Drop}
	caught, lost := 0, 0
	for _, d := range ds {
		v := g.Judge(d)
		if v.Keep == o.Flags(d) {
			t.Fatal("the gate does not drop what the oracle flags")
		}
		if !v.Keep && noise[d] {
			caught++
		}
		if !v.Keep && !noise[d] {
			lost++
		}
	}
	if c, l := float64(caught)/5000, float64(lost)/15000; math.Abs(c-0.9) > 0.015 || math.Abs(l-0.05) > 0.01 {
		t.Errorf("caught %.3f, lost %.3f", c, l)
	}
	s := Gate{Scorer: o, Policy: Soft}
	for _, d := range ds[:8] {
		v := s.Judge(d)
		want := math.Log((1 - 0.05) / (1 - 0.9))
		if o.Flags(d) {
			want = math.Log(0.05 / 0.9)
		}
		if math.Abs(v.LLR-want) > 1e-9 {
			t.Errorf("soft ratio %g, want %g", v.LLR, want)
		}
	}
}

// FitSNR learns that weak echoes are noise, and knows its prior.
func TestFitSNR(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	var ds []*feed.Detection
	var y []bool
	for i := range 4000 {
		bad := i%5 == 0
		snr := 20 + 5*r.NormFloat64()
		if bad {
			snr = 13 + 1.5*r.NormFloat64()
		}
		ds = append(ds, &feed.Detection{Mode: "ground", SNR: snr})
		y = append(y, bad)
	}
	s := FitSNR(ds, y)
	if g := (&feed.Detection{Mode: "ground"}); math.Abs(s.Prior(g)-0.2) > 1e-9 {
		t.Errorf("prior %g", s.Prior(g))
	}
	weak, strong := s.Prob(&feed.Detection{Mode: "ground", SNR: 13}), s.Prob(&feed.Detection{Mode: "ground", SNR: 25})
	if weak < 0.5 || strong > 0.05 {
		t.Errorf("weak echoes %.3f, strong %.3f", weak, strong)
	}
	if p := s.Prob(&feed.Detection{Mode: "air", SNR: 13}); p != s.Share {
		t.Errorf("a mode it never saw gets %g, not the prior", p)
	}
}

// Rebase keeps the ratio and changes the prior.
func TestRebase(t *testing.T) {
	if p := Rebase(0.5, 0.5, 0.9); math.Abs(p-0.9) > 1e-9 {
		t.Errorf("an answer that says nothing takes the prior of here: %g", p)
	}
	p := Rebase(0.3, 0.05, 0.9)
	if math.Abs(Ratio(p, 0.9, 50)-Ratio(0.3, 0.05, 50)) > 1e-9 {
		t.Error("the ratio changed")
	}
	g := Gate{Scorer: fixed{}, Policy: Drop, Here: 0.9, Prior: 0.05}
	if g.Judge(det(0.3)).Keep {
		t.Error("where nine in ten are noise, 0.3 at a prior of 0.05 is noise")
	}
}

// The priors of hrr's noise model are those of its file.
func TestProbPriors(t *testing.T) {
	b, err := os.ReadFile("../hrr/models/noiseprob.json")
	if err != nil {
		t.Fatal(err)
	}
	var m struct {
		Modes []struct{ Prior float64 }
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	for k, mode := range []string{"", "ground", "maritime", "air"} {
		if got := (Prob{}).Prior(&feed.Detection{Mode: mode}); mode != "" && (m.Modes[k].Prior != got || got <= 0 || got >= 1) {
			t.Errorf("%s: the file says %g, the gate %g", mode, m.Modes[k].Prior, got)
		}
	}
}

// Calibrate gives each bin its share of noise.
func TestCalibrate(t *testing.T) {
	var ds []*feed.Detection
	var y []bool
	for i := range 1000 {
		// A score of 0.9 is noise three times in four, 0.1 once in a hundred.
		if i < 400 {
			ds, y = append(ds, &feed.Detection{Mode: "air", RCS: 0.9}), append(y, i%4 != 0)
		} else {
			ds, y = append(ds, &feed.Detection{Mode: "air", RCS: 0.1}), append(y, i%100 == 0)
		}
	}
	c := Calibrate(fixed{}, ds, y, 10)
	if p := c.Prob(det9()); math.Abs(p-0.75) > 0.01 {
		t.Errorf("0.9 gives %g", p)
	}
	if share := c.Prior(det9()); math.Abs(share-(300+6)/1000.0) > 1e-9 {
		t.Errorf("share %g", share)
	}
}

func det9() *feed.Detection { return &feed.Detection{Mode: "air", RCS: 0.9} }
