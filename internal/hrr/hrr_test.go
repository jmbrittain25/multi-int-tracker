package hrr

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// The ground mode's bins and resolution.
const (
	testBin = 0.1666
	testRes = 0.2966
)

// synthetic makes a detection of the ground mode whose profile holds scatterers
// at metres from the start with powers in dB above the mean noise, each a bell
// of half-power width testRes, over noise averaged over three intervals as the
// simulator's radar has it.
func synthetic(bins int, seed uint64, at, db []float64) *feed.Detection {
	r := rand.New(rand.NewPCG(seed, 1))
	p := make([]float32, bins)
	for i := range p {
		v := (r.ExpFloat64() + r.ExpFloat64() + r.ExpFloat64()) / 3
		x := float64(i) * testBin
		for k := range at {
			u := (x - at[k]) / testRes
			v += math.Pow(10, db[k]/10) * math.Exp(-4*math.Ln2*u*u)
		}
		p[i] = float32(10 * math.Log10(v))
	}
	return &feed.Detection{Mode: "ground", SNR: 25, RCS: 10, HRR: feed.HRR{Resolution: testRes, BinSpacing: testBin, Noise: 0, Profile: p}}
}

// ideal sees the whole extent whatever the SNR and aspect.
var ideal = Model{Shapes: [4]Shape{wire.Ground: {Width: 0.3, WidthSD: 0.1, Height: 0.3, HeightSD: 0.05, Floor: 0.15, Least: 4,
	SNR: []float64{20}, Seen: []float64{1}, Spread: []float64{0.05}, Aspect: []float64{0}, Facing: []float64{1}}}}

func TestPoint(t *testing.T) {
	for seed := range uint64(20) {
		d := synthetic(128, seed, []float64{10.3}, []float64{30})
		l := Prepare(d, 0, 0)
		f := Extract(&l)
		if f.Extent > testRes {
			t.Errorf("seed %d: a point reaches %.2f m, more than a resolution cell", seed, f.Extent)
		}
		if f.Peaks != 1 || f.TopShare < 0.8 {
			t.Errorf("seed %d: a point has %d peaks, %.2f of its energy in the strongest", seed, f.Peaks, f.TopShare)
		}
		if math.Abs(l.Centroid()*testBin-10.3) > testBin {
			t.Errorf("seed %d: the middle is at %.2f m, not 10.3", seed, l.Centroid()*testBin)
		}
		c := Chip(&l)
		top := 0
		for i, v := range c {
			if v > c[top] {
				top = i
			}
		}
		if len(c) != ChipBins || top < ChipBins/2-1 || top > ChipBins/2+1 || l.Scale() != 1 {
			t.Errorf("seed %d: the chip's peak is at %d of %d with scale %d", seed, top, len(c), l.Scale())
		}
	}
}

func TestTwoScatterers(t *testing.T) {
	for seed := range uint64(20) {
		d := synthetic(128, seed, []float64{8, 11}, []float64{25, 22})
		l := Prepare(d, 0, 0)
		f := Extract(&l)
		if f.Peaks != 2 {
			t.Errorf("seed %d: %d dominant peaks, not 2", seed, f.Peaks)
		}
		if math.Abs(f.Spacing-3) > testBin {
			t.Errorf("seed %d: spacing %.2f m, not 3", seed, f.Spacing)
		}
		if math.Abs(f.Extent-3) > testRes {
			t.Errorf("seed %d: extent %.2f m, not 3 within a resolution cell", seed, f.Extent)
		}
		if f.PeakAt[0] > 2*testRes || math.Abs(f.PeakAt[1]-f.PeakAt[0]-3) > testBin {
			t.Errorf("seed %d: the strongest peaks are %.2f and %.2f m from the start, not near 0 and 3", seed, f.PeakAt[0], f.PeakAt[1])
		}
	}
}

// box is a target of length long ends on: bright ends and weaker parts between.
func box(seed uint64, long float64) *feed.Detection {
	at, db := []float64{5, 5 + long}, []float64{28, 26}
	r := rand.New(rand.NewPCG(seed, 2))
	for x := 5 + 0.7; x < 5+long-0.5; x += 0.7 {
		at, db = append(at, x), append(db, 12+8*r.Float64())
	}
	return synthetic(128, seed, at, db)
}

func TestLengthEndsOn(t *testing.T) {
	for seed := range uint64(20) {
		l := Prepare(box(seed, 10), 0, 0)
		f := extract(&l, &ideal)
		if math.Abs(f.Length-10) > testRes {
			t.Errorf("seed %d: ends on, a box of 10 m is %.2f m long", seed, f.Length)
		}
		if f.Length > 10+testRes && f.MinLength > f.Length {
			t.Errorf("seed %d: the least length %.2f is above the length %.2f", seed, f.MinLength, f.Length)
		}
	}
}

// The sigma of the length grows from ends on to broadside. The fitted model
// starts higher ends on than at 20 degrees, as vehicles seen ends on show very
// different shares of themselves on the base recording; from there it grows,
// or stays within a few percent.
func TestVarianceGrowsToBroadside(t *testing.T) {
	l := Prepare(box(1, 10), 0, 0)
	for _, m := range []*Model{&ideal, &Default} {
		last := 0.0
		for _, a := range []float64{0, 20, 40, 60, 75, 85, 90} {
			l.Aspect, l.AspectSD = a, 5
			f := extract(&l, m)
			rel := math.Sqrt(f.LengthVar) / f.Length
			if a > 0 && rel < 0.97*last && (m == &ideal || a > 20) {
				t.Errorf("at %g degrees the length %.1f m has a relative sigma of %.2f, less than %.2f before", a, f.Length, rel, last)
			}
			if a == 90 && rel < 0.3 {
				t.Errorf("broadside the length is known to %.2f of itself", rel)
			}
			last = rel
		}
	}
}

func TestFlatNoise(t *testing.T) {
	var noise, harder, target float64
	for seed := range uint64(20) {
		// What the simulator's noise that passed looks like: one detection
		// cell of noise a little stronger than the rest.
		cell := func(db float32) Look {
			d := synthetic(128, seed, nil, nil)
			for i := 46; i < 82; i++ {
				d.HRR.Profile[i] += db
			}
			return Prepare(d, math.NaN(), 0)
		}
		l := cell(1)
		f := Extract(&l)
		if r := Rules(&l, &f); r < 4.0/6 {
			t.Errorf("seed %d: noise holds %.2f of the rules: %+v", seed, r, f)
		}
		noise += NoiseProb(&l)
		// A cell of 2.5 dB more than the noise, where a few bins pass the
		// threshold by chance and make an extent of a few metres.
		l = cell(2.5)
		harder += NoiseProb(&l)
		lt := Prepare(box(seed, 6), math.NaN(), 0)
		ft := Extract(&lt)
		if r := Rules(&lt, &ft); r > 2.0/6 {
			t.Errorf("seed %d: a target holds %.2f of the rules of noise", seed, r)
		}
		target += NoiseProb(&lt)
	}
	if noise < 10*target || harder < 10*target {
		t.Errorf("noise is noise by %.3f, stronger noise by %.3f, targets by %.3f", noise/20, harder/20, target/20)
	}
	t.Logf("noise is noise by %.3f, stronger noise by %.3f, targets by %.5f", noise/20, harder/20, target/20)
}

func TestEmpty(t *testing.T) {
	l := Prepare(&feed.Detection{Mode: "air"}, 10, 10)
	f := Extract(&l)
	if !l.Empty() || !math.IsNaN(f.Extent) || NoiseProb(&l) != 1 || len(Chip(&l)) != ChipBins {
		t.Errorf("a look without a profile: %+v", f)
	}
}

func TestLongTargetShrinks(t *testing.T) {
	var at, db []float64
	for x := 20.0; x < 280; x += 2 {
		at, db = append(at, x), append(db, 20)
	}
	d := synthetic(2048, 3, at, db)
	l := Prepare(d, math.NaN(), 0)
	if k := l.Scale(); k != 16 || l.ChipMetres() != 16*testBin {
		t.Errorf("a ship of 260 m in the ground mode is shrunk by %d", k)
	}
	c := Chip(&l)
	lit := 0
	for _, v := range c {
		if v > 6 {
			lit++
		}
	}
	if lit < 90 || lit > 110 {
		t.Errorf("%d of the chip's bins are lit, not about 100", lit)
	}
}

func TestMirror(t *testing.T) {
	for _, c := range [][3]int{{-1, 10, 0}, {-3, 10, 2}, {10, 10, 9}, {12, 10, 7}, {5, 10, 5}, {-25, 10, 4}} {
		if got := mirror(c[0], c[1]); got != c[2] {
			t.Errorf("mirror(%d, %d) = %d, not %d", c[0], c[1], got, c[2])
		}
	}
}

func BenchmarkLook(b *testing.B) {
	for _, n := range []int{128, 256, 640, 2048} {
		var at, db []float64
		for x := 5.0; x < float64(n)*testBin*0.6; x += 1.3 {
			at, db = append(at, x), append(db, 15)
		}
		d := synthetic(n, 1, at, db)
		l := Prepare(d, 40, 10)
		b.Run("prepare/"+itoa(n), func(b *testing.B) {
			for b.Loop() {
				Prepare(d, 40, 10)
			}
		})
		b.Run("extract/"+itoa(n), func(b *testing.B) {
			for b.Loop() {
				Extract(&l)
			}
		})
		b.Run("noise/"+itoa(n), func(b *testing.B) {
			f := Extract(&l)
			for b.Loop() {
				NoiseModel.Prob(&l, &f)
			}
		})
		b.Run("chip/"+itoa(n), func(b *testing.B) {
			for b.Loop() {
				Chip(&l)
			}
		})
		b.Run("all/"+itoa(n), func(b *testing.B) {
			for b.Loop() {
				l := Prepare(d, 40, 10)
				f := Extract(&l)
				Rules(&l, &f)
				NoiseModel.Prob(&l, &f)
			}
		})
	}
}

func itoa(n int) string {
	s := ""
	for ; n > 0; n /= 10 {
		s = string(rune('0'+n%10)) + s
	}
	return s
}
