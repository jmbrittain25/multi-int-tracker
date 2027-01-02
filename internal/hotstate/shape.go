package hotstate

import (
	"fmt"
	"math"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/nn"
)

// Shape is a few numbers of one profile that do not depend on its strength, so
// that they stay when RCS wanders: how long, how many strong scatterers, how far
// apart, and how the power is spread. They are cheap: two passes over the bins.
//
// All but Extent are read from the stretch that holds the target: the bins
// around the strongest one that are well above noise and above its side lobes,
// across gaps of a few metres (more for ships, whose decks lie apart), as the
// radar itself finds it. Noise that passes a threshold far from the target then
// does not make it look long.
type Shape struct {
	OK bool
	// Extent is as fusion.Attributes reads it: from the spread of all power above
	// four times noise, less the resolution, in metres.
	Extent float64
	// Span is the length of the stretch, less one resolution, in metres.
	Span float64
	// Peaks counts scatterers: local maxima in the stretch within 20 dB of the
	// strongest.
	Peaks int
	// Spacing is the median distance between neighbouring peaks, metres.
	Spacing float64
	// Top is the share of the power of the stretch in its strongest bin.
	Top float64
	// Width is how many metres the power fills, as exp of its entropy.
	Width float64
	// Spread is one sigma of the power along range within the stretch, over Span.
	Spread float64
	// Skew is the third moment of the power along range over the cube of its
	// spread: the sign says whether the strong end is near or far.
	Skew float64
}

// Gaps are the metres without an echo that may lie within one target, for the
// ground, maritime and air search modes, as the simulator's radar has them.
var Gaps = map[string]float64{"ground": 4, "maritime": 60, "air": 15}

// ShapeOf reads a profile.
func ShapeOf(d *feed.Detection) Shape {
	var s Shape
	h := &d.HRR
	n := len(h.Profile)
	if n < 3 || h.BinSpacing <= 0 {
		return s
	}
	noise := math.Pow(10, h.Noise/10)
	p := make([]float64, n)
	top, at := 0.0, 0
	var sum, m1, m2 float64
	for i, v := range h.Profile {
		x := math.Pow(10, float64(v)/10)
		p[i] = x
		if x > top {
			top, at = x, i
		}
		if x > 4*noise {
			c := x - noise
			f := float64(i)
			sum, m1, m2 = sum+c, m1+c*f, m2+c*f*f
		}
	}
	if top <= 8*noise || sum <= 0 {
		return s
	}
	s.OK = true
	bin := h.BinSpacing
	res := h.Resolution
	if res <= 0 {
		res = 2 * bin
	}
	mean := m1 / sum
	v := m2/sum - mean*mean
	s.Extent = max(math.Sqrt(12*max(v*bin*bin-(res/2.355)*(res/2.355), 0)), res/2)

	// The stretch: noise alone passes 4.6 times its mean once in ten thousand
	// bins of three averaged intervals; side lobes of the window lie 35 dB down.
	least := max(4.6*noise, top*1e-3)
	gap := int(math.Ceil(Gaps[d.Mode] / bin))
	if gap == 0 {
		gap = int(math.Ceil(10 / bin))
	}
	first, last := at, at
	for i := at - 1; i >= 0 && first-i <= gap; i-- {
		if p[i] > least {
			first = i
		}
	}
	for i := at + 1; i < n && i-last <= gap; i++ {
		if p[i] > least {
			last = i
		}
	}
	s.Span = max(float64(last-first+1)*bin-res, res/2)
	var all, c1, c2 float64
	for i := first; i <= last; i++ {
		c := max(p[i]-noise, 0)
		f := float64(i)
		all, c1, c2 = all+c, c1+c*f, c2+c*f*f
	}
	mu := c1 / all
	sd := math.Sqrt(max(c2/all-mu*mu, 1e-9))
	s.Spread = sd * bin / max(s.Span, bin)
	var ent, m3 float64
	for i := first; i <= last; i++ {
		if c := max(p[i]-noise, 0) / all; c > 0 {
			z := (float64(i) - mu) / sd
			m3 += c * z * z * z
			ent -= c * math.Log(c)
		}
	}
	s.Skew = m3
	s.Width = math.Exp(ent) * bin
	s.Top = (top - noise) / all
	var peaks []int
	for i := first; i <= last; i++ {
		if p[i] >= top/100 && (i == 0 || p[i] >= p[i-1]) && (i == n-1 || p[i] > p[i+1]) {
			peaks = append(peaks, i)
		}
	}
	s.Peaks = len(peaks)
	if len(peaks) > 1 {
		gaps := make([]float64, len(peaks)-1)
		for i := range gaps {
			gaps[i] = float64(peaks[i+1]-peaks[i]) * bin
		}
		s.Spacing = median(gaps)
	}
	return s
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	w := slices.Clone(v)
	slices.Sort(w)
	if len(w)%2 == 1 {
		return w[len(w)/2]
	}
	return (w[len(w)/2-1] + w[len(w)/2]) / 2
}

// Columns are the shape numbers of a look, for lab.Recording.WriteLooks: those
// of ShapeOf (s_), then those of internal/hrr (h_), with the length at the true
// aspect.
func Columns() ([]string, func(d *feed.Detection, course, aspect float64) []float64) {
	names := []string{"s_extent", "s_span", "s_peaks", "s_spacing", "s_top", "s_width", "s_spread", "s_skew",
		"h_extent", "h_extent_sd", "h_gain", "h_spread", "h_length", "h_length_sd", "h_min_length", "h_peaks", "h_all_peaks",
		"h_spacing", "h_top_share", "h_fill", "h_skew", "h_kurtosis", "h_entropy", "h_symmetry", "h_proj"}
	return names, func(d *feed.Detection, course, aspect float64) []float64 {
		o := make([]float64, 0, len(names))
		if s := ShapeOf(d); s.OK {
			o = append(o, s.Extent, s.Span, float64(s.Peaks), s.Spacing, s.Top, s.Width, s.Spread, s.Skew)
		} else {
			for range 8 {
				o = append(o, math.NaN())
			}
		}
		l := hrr.Prepare(d, aspect, d.Grazing)
		f := hrr.Extract(&l)
		return append(o, f.Extent, math.Sqrt(f.ExtentVar), f.Gain, f.Spread, f.Length, math.Sqrt(f.LengthVar), f.MinLength,
			float64(f.Peaks), float64(f.AllPeaks), f.Spacing, f.TopShare, f.Fill, f.Skew, f.Kurtosis, f.Entropy, f.Symmetry,
			hrr.Default.Projection(l.Mode, aspect, d.Grazing))
	}
}

// LearnedColumns are what the network of internal/hrr/nn says of a look: the
// embedding, the class probabilities and the log length with its variance.
func LearnedColumns() ([]string, func(d *feed.Detection, course, aspect float64) []float64) {
	m := nn.Default()
	var names []string
	for i := range m.EmbedLen {
		names = append(names, fmt.Sprintf("e%d", i))
	}
	for _, c := range m.Classes {
		names = append(names, "p_"+c)
	}
	names = append(names, "nn_loglen", "nn_loglen_var", "nn_noise_logit")
	return names, func(d *feed.Detection, course, aspect float64) []float64 {
		o := make([]float64, 0, len(names))
		l := hrr.Prepare(d, math.NaN(), d.Grazing)
		if l.Empty() {
			for range names {
				o = append(o, math.NaN())
			}
			return o
		}
		r := m.Run(hrr.Chip(&l), hrr.Side(&l))
		for _, v := range r.Embedding {
			o = append(o, float64(v))
		}
		for _, v := range r.Classes {
			o = append(o, float64(v))
		}
		return append(o, float64(r.LogLength), float64(r.LogLengthVar), float64(r.NoiseLogit))
	}
}

// Both are Columns and LearnedColumns.
func Both() ([]string, func(d *feed.Detection, course, aspect float64) []float64) {
	a, f := Columns()
	b, g := LearnedColumns()
	return append(a, b...), func(d *feed.Detection, course, aspect float64) []float64 {
		return append(f(d, course, aspect), g(d, course, aspect)...)
	}
}
