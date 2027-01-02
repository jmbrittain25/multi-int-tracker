package multi

import (
	"math"
	"testing"
)

// point is a scatterer in the frame of the body: x to the nose, y to the right.
type point struct{ x, y, sigma float64 }

// synth makes a look at scatterers from an aspect, without random noise: every
// bin holds the mean noise and the response of the window to each scatterer.
func synth(pts []point, aspect, grazing float64) Look {
	const n = 256
	l := Look{Aspect: aspect, AspectSigma: 1, Grazing: grazing, Bandwidth: 600e6, Bin: 0.17, Resolution: 0.3,
		Noise: 1e-3, Mode: "ground", RCS: 10, RCSSigma: 1, SNR: 30}
	l.Power = make([]float64, n)
	sn, cs := math.Sincos(aspect * math.Pi / 180)
	ce := math.Cos(grazing * math.Pi / 180)
	for k := range l.Power {
		l.Power[k] = l.Noise
	}
	for _, p := range pts {
		at := float64(n)/2 - (p.x*cs+p.y*sn)*ce/l.Bin
		for k := range l.Power {
			x := (float64(k) - at) * l.Bin / l.Resolution
			l.Power[k] += p.sigma * math.Exp(-4*math.Ln2*x*x)
		}
	}
	return l
}

func TestPrepareFindsTheTarget(t *testing.T) {
	l := synth([]point{{-5, 0, 1}, {0, 0, 0.3}, {5, 0, 1}}, 0, 0)
	tg := Prepare(&l)
	if !tg.OK {
		t.Fatal("no target")
	}
	long := float64(tg.Last-tg.First) * l.Bin
	if long < 10 || long > 11.5 {
		t.Errorf("bins with the target span %.2f m, want about 10 and a little blur", long)
	}
	if math.Abs(tg.Centroid-128) > 2 {
		t.Errorf("centroid %.1f, want 128", tg.Centroid)
	}
	if tg.Extent < 10 || !(tg.LogSigma > 0) {
		t.Errorf("extent %.1f, log sigma %.2f", tg.Extent, tg.LogSigma)
	}
	// Noise alone has no target.
	for k := range l.Power {
		l.Power[k] = l.Noise
	}
	if tg := Prepare(&l); tg.OK {
		t.Error("found a target in flat noise")
	}
}

func TestFitExtentGivesLengthAndWidth(t *testing.T) {
	const L, W = 30.0, 8.0
	var looks []Look
	var ts []Target
	for _, a := range []float64{5, 30, 60, 85, 120, 150, 175} {
		l := Look{Aspect: a, AspectSigma: 2, Grazing: 0, Mode: "ground", Bin: 0.17, Resolution: 0.3}
		e := L*math.Abs(math.Cos(a*math.Pi/180)) + W*math.Abs(math.Sin(a*math.Pi/180))
		looks = append(looks, l)
		ts = append(ts, Target{OK: true, Extent: e, LogSigma: 0.05, Floor: 0.2})
	}
	f := fitExtent(looks, ts, nil)
	if !f.ok {
		t.Fatal("no fit")
	}
	if math.Abs(f.L-L) > 0.05*L || math.Abs(f.W-W) > 0.1*W {
		t.Errorf("fit %.1f x %.1f, want %v x %v", f.L, f.W, L, W)
	}
	if !(f.cov[0] > 0 && f.cov[2] > 0) {
		t.Errorf("covariance %v", f.cov)
	}
	// One far wrong look does not carry the fit.
	ts[3].Extent = 90
	g := fitExtent(looks, ts, nil)
	if math.Abs(g.L-L) > 0.1*L {
		t.Errorf("with an outlier: length %.1f, want %v", g.L, L)
	}
}

func TestOneLengthAndCombined(t *testing.T) {
	l := Look{Aspect: 0, AspectSigma: 1, Grazing: 0}
	tg := Target{OK: true, Extent: 20, LogSigma: 0.1, Floor: 0.2}
	L, s := OneLength(&l, &tg)
	if math.Abs(L-20) > 1e-6 || !(s > 0.09 && s < 0.2) {
		t.Errorf("nose on: %.2f ± %.3f", L, s)
	}
	l.Aspect, l.AspectSigma = 88, 30
	_, s2 := OneLength(&l, &tg)
	if s2 < 3*s {
		t.Errorf("near the beam with a doubtful course the sigma %.2f should be much more than %.2f", s2, s)
	}
	m, _ := Combined([]float64{10, 40, math.NaN()}, []float64{0.1, 1, 0.1})
	if m < 10 || m > 11 {
		t.Errorf("combined %.2f, want near the sure 10", m)
	}
}

func TestTomogramFindsTwoScatterers(t *testing.T) {
	pts := []point{{-8, 0, 1}, {-4, 0, 0.1}, {0, 0, 0.1}, {4, 0, 0.1}, {8, 0, 1}}
	var looks []Look
	var ts []Target
	for a := 0.0; a < 180; a += 15 {
		l := synth(pts, a, 0)
		looks = append(looks, l)
		ts = append(ts, Prepare(&l))
	}
	im := tomogram(looks, ts, 16, nil)
	if !im.ok {
		t.Fatalf("no image, coverage %.0f", im.coverage)
	}
	if im.length < 14 || im.length > 22 {
		t.Errorf("image length %.1f, want about 16", im.length)
	}
	if im.width > 6 {
		t.Errorf("image width %.1f, want small", im.width)
	}
	if len(im.scatters) < 2 {
		t.Fatalf("scatterers %v", im.scatters)
	}
	for _, s := range im.scatters[:2] {
		if math.Abs(math.Abs(s[0])-8) > 1.5 || math.Abs(s[1]) > 1.5 {
			t.Errorf("scatterer at %.1f, %.1f, want ±8, 0", s[0], s[1])
		}
	}
	// A narrow span gives no image.
	if im := tomogram(looks[:1], ts[:1], 16, nil); im.ok {
		t.Error("an image from one look")
	}
}

func TestLayoutKnowsTheNose(t *testing.T) {
	pts := []point{{10, 0, 1}, {6, 0, 0.1}, {2, 0, 0.2}, {-2, 0, 0.1}, {-6, 0, 0.2}}
	for _, a := range []float64{15, 165, 200, 340} {
		l := synth(pts, a, 0)
		tg := Prepare(&l)
		lay, n := layout([]Look{l}, []Target{tg}, 20, nil)
		if n != 1 {
			t.Fatalf("aspect %v: %d looks in the layout", a, n)
		}
		top := 0
		for j := range lay {
			if lay[j] > lay[top] {
				top = j
			}
		}
		if u := (float64(top)+0.5)/layoutBins*2*layoutHalf - layoutHalf; u < 0.1 {
			t.Errorf("aspect %v: strongest part at %.2f of the length, want toward the nose", a, u)
		}
	}
}

func TestCoverage(t *testing.T) {
	if c := coverage([]float64{10, 20, 190}); math.Abs(c-10) > 1e-9 {
		t.Errorf("coverage %v, want 10: 190 is the line of 10", c)
	}
	if c := coverage([]float64{0, 60, 120}); math.Abs(c-120) > 1e-9 {
		t.Errorf("coverage %v, want 120", c)
	}
}

func TestRCSOnlyInSharedGeometry(t *testing.T) {
	a := []float32{5, 20, 3, 40, 10, 1}
	b := []float32{5, 20.5, 2, 41, 30, 1}
	llr, n := rcsSame(a, b)
	if n != 1 || llr <= 0 {
		t.Errorf("one shared bin that agrees: llr %.2f over %d", llr, n)
	}
	c := []float32{5, 35, 2}
	if llr, _ := rcsSame(a, c); llr >= 0 {
		t.Errorf("15 dB apart in the same geometry: llr %.2f", llr)
	}
}

func TestExtractorsByName(t *testing.T) {
	for _, name := range []string{"classic", "single"} {
		x, ok := Lookup(name)
		if !ok || x.Name() != name {
			t.Fatalf("no %s", name)
		}
		mk := func(half float64) []Look {
			var pts []point
			for x := -half; x <= half; x += 2 {
				pts = append(pts, point{x, 0.5 * math.Sin(x), 0.3 + 0.2*math.Cos(x)})
			}
			var o []Look
			for a := 10.0; a < 180; a += 20 {
				o = append(o, synth(pts, a, 10))
			}
			return o
		}
		a, b, c := x.Summarize(mk(6)), x.Summarize(mk(6)), x.Summarize(mk(20))
		if a.N != 9 || math.IsNaN(a.Length) || len(a.ClassLL) != len(Classes()) || len(a.NoiseProb) != 9 {
			t.Fatalf("%s: summary %+v", name, a)
		}
		if c.Length < 2*a.Length {
			t.Errorf("%s: lengths %.1f and %.1f of targets 12 and 40 m long", name, a.Length, c.Length)
		}
		// What Same weighs, before it is calibrated: sizes agree for the same.
		f := x.(Featured)
		if f.PairFeatures(&a, &b)[0] <= f.PairFeatures(&a, &c)[0] {
			t.Errorf("%s: lengths agree %.2f for the same, %.2f for another", name, f.PairFeatures(&a, &b)[0], f.PairFeatures(&a, &c)[0])
		}
		if s := x.Same(&a, &c); math.IsNaN(s) {
			t.Errorf("%s: same is NaN", name)
		}
	}
}

func TestMatchOnlyInTheSameGeometry(t *testing.T) {
	pts := []point{{-6, 0, 1}, {-2, 0, 0.3}, {1, 0, 0.6}, {5, 0, 0.2}}
	set := func(aspect, grazing, bw float64) []float32 {
		l := synth(pts, aspect, grazing)
		l.Bandwidth = bw
		tg := Prepare(&l)
		return matchEntries([]Look{l}, []Target{tg}, nil)
	}
	a := set(30, 10, 600e6)
	if c, n := matchSame(a, set(33, 12, 600e6), false); n != 1 || c < 0.7 {
		t.Errorf("near geometry: corr %.2f over %d", c, n)
	}
	if _, n := matchSame(a, set(30, 10, 300e6), false); n != 0 {
		t.Error("compared across bandwidths")
	}
	if _, n := matchSame(a, set(45, 10, 600e6), false); n != 0 {
		t.Error("compared 15 degrees apart")
	}
}
