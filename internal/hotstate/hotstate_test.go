package hotstate

import (
	"encoding"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// ship makes a maritime detection of a target of length long metres, seen
// from bearing degrees with the target heading north, with RCS rcs.
func ship(r *rand.Rand, id string, long, bearing, rcs float64, t time.Time) *feed.Detection {
	d := &feed.Detection{Header: feed.Header{ID: id, Collected: t, Sensor: "MTI-1"}, Mode: "maritime", SNR: 35,
		RCS: rcs + r.NormFloat64(), RCSSigma: 0.8, Grazing: 20, LookBearing: bearing}
	h := &d.HRR
	h.Bandwidth, h.Resolution, h.BinSpacing, h.Noise = 150e6, 1.19, 0.67, -10
	h.Profile = make([]float32, 256)
	ext := long * math.Abs(math.Cos(bearing*math.Pi/180)) * math.Cos(20*math.Pi/180)
	for i := range h.Profile {
		x := (float64(i) - 128) * h.BinSpacing
		v := 1e-1 * r.ExpFloat64()
		if math.Abs(x) < ext/2 {
			v += 1e3 * r.ExpFloat64()
		}
		h.Profile[i] = float32(10 * math.Log10(v))
	}
	return d
}

func TestWays(t *testing.T) {
	t0 := time.Date(2027, 1, 4, 7, 0, 0, 0, time.UTC)
	for _, way := range Ways {
		t.Run(way, func(t *testing.T) {
			f, err := New(way)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := mht.New(mht.Config{Features: f}); err != nil {
				t.Fatal(err)
			}
			r := rand.New(rand.NewPCG(1, 2))
			s := f.New()
			for i := range 12 {
				d := ship(r, "a", 200, 30+float64(i), 40, t0.Add(time.Duration(i)*time.Minute))
				s.Take(d, 0, 0.05)
			}
			// The same ship a little later, and a boat of 20 m of less RCS.
			same := ship(r, "s", 200, 43, 40, t0.Add(13*time.Minute))
			other := ship(r, "o", 20, 43, 25, t0.Add(13*time.Minute))
			a, b := s.Compare(same, 0, 0.05), s.Compare(other, 0, 0.05)
			if !(a > b) || math.IsNaN(a) || math.IsNaN(b) {
				t.Errorf("same ship scores %.2f, another %.2f", a, b)
			}
			// A copy does not change with the original; only what is learned of
			// anything in the search mode, which all tracks share, moves a little.
			c := s.(mht.Branching).Clone()
			s.Take(other, 0, 0.05)
			if got := c.Compare(same, 0, 0.05); math.Abs(got-a) > 0.1 {
				t.Errorf("the copy changed: %.3f, was %.3f", got, a)
			}
			// A handoff gives what compares alike.
			p, ok := c.(encoding.BinaryMarshaler)
			if !ok {
				t.Fatal("cannot be handed over")
			}
			bs, err := p.MarshalBinary()
			if err != nil {
				t.Fatal(err)
			}
			rc, ok := f.(interface {
				Receive([]byte) (feedtracker.FeatureState, error)
			})
			if !ok {
				t.Fatal("cannot be received")
			}
			back, err := rc.Receive(bs)
			if err != nil {
				t.Fatal(err)
			}
			if got := back.Compare(same, 0, 0.05); math.Abs(got-a) > 0.3 {
				t.Errorf("after a handoff of %d bytes the same ship scores %.2f, before %.2f", len(bs), got, a)
			}
			t.Logf("%s: same %.2f, other %.2f, handoff %d bytes", way, a, b, len(bs))
		})
	}
}

func TestGatedSaysNothingFromAnotherSide(t *testing.T) {
	g := NewAttr(true)
	s := g.New().(*attrState)
	r := rand.New(rand.NewPCG(3, 4))
	t0 := time.Date(2027, 1, 4, 7, 0, 0, 0, time.UTC)
	for i := range 5 {
		s.g.take(ship(r, "a", 100, 30+float64(i), 40, t0.Add(time.Duration(i)*time.Minute)), 0, 0.05)
	}
	if v := s.g.compare(ship(r, "b", 100, 120, 10, t0.Add(10*time.Minute)), 0, 0.05); v != 0 {
		t.Errorf("a look from 85 degrees away scores %.2f, not 0", v)
	}
	if v := s.g.compare(ship(r, "c", 100, 36, 10, t0.Add(10*time.Minute)), 0, 0.05); v >= 0 {
		t.Errorf("a look from the same side 30 dB weaker scores %.2f", v)
	}
	// Before the track has a course, looks wait and are placed later.
	w := g.New().(*attrState)
	w.g.take(ship(r, "d", 100, 30, 40, t0), 0, 9)
	if len(w.g.cells) != 0 || len(w.g.wait) != 1 {
		t.Fatalf("%d cells, %d waiting", len(w.g.cells), len(w.g.wait))
	}
	w.g.take(ship(r, "e", 100, 31, 40, t0.Add(time.Minute)), 0, 0.05)
	if len(w.g.cells) != 1 || w.g.cells[0].n != 2 {
		t.Errorf("cells %+v", w.g.cells)
	}
}

func TestHarsh(t *testing.T) {
	h, err := Harshness("harsh")
	if err != nil {
		t.Fatal(err)
	}
	// Smooth in aspect: near sides alike, far ones not.
	var near, far float64
	n := 2000
	for i := range n {
		id := string(rune('a'+i%26)) + string(rune('a'+i/26%26))
		a := float64(i % 360)
		f := func(az float64) float64 {
			return (&Harsh{Seed: 1, Aspect: h.Aspect, AspectCorr: h.AspectCorr, GrazingCorr: h.GrazingCorr}).Offset(id, az, 20, "", "")
		}
		near += math.Pow(f(a)-f(a+1), 2)
		far += math.Pow(f(a)-f(a+30), 2)
	}
	near, far = math.Sqrt(near/float64(n)), math.Sqrt(far/float64(n))
	if near > 2.5 || far < 4.5 {
		t.Errorf("differences 1 degree apart %.2f dB, 30 apart %.2f dB", near, far)
	}
	// The echo far above noise moves with RCS; noise moves only with the
	// calibration, as its stated level does.
	d := &feed.Detection{Header: feed.Header{ID: "x", Sensor: "MTI-2"}, RCS: 10, HRR: feed.HRR{Noise: -20, Profile: []float32{-20, 30}}}
	v := h.Apply(d, "e1", 10, 20)
	cal := float64(d.HRR.Noise) + 20
	if math.Abs(d.RCS-10-v) > 1e-9 || math.Abs(float64(d.HRR.Profile[1])-30-v) > 1e-3 || math.Abs(float64(d.HRR.Profile[0])+20-cal) > 1e-3 {
		t.Errorf("RCS and profile moved apart: %v %v by %v, calibration %v", d.RCS, d.HRR.Profile, v, cal)
	}
}
