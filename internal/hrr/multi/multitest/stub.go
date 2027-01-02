// Package multitest holds a plain reader of many looks, for tests and as the
// floor that real extractors must beat. It registers itself as "stub".
//
// It knows nothing of the library or of the shapes of classes. Each look gives
// the extent of the strong bins around the target; the largest extent over the
// set stands for the length, and the classes are judged by that length alone.
// Two sets are one entity as far as their lengths agree. A look with no strong
// bin is likely a false alarm, more so when the others of its set have some.
package multitest

import (
	"math"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

func init() { multi.Register("stub", func() multi.Extractor { return Stub{} }) }

// Stub reads a set of looks by their extents alone.
type Stub struct{}

func (Stub) Name() string { return "stub" }

const (
	strong = 6.0   // bins this many times the noise are of the target
	reach  = 200.0 // metres around the measured range that may hold it
)

// Extent is the length along the line of sight between the outermost strong
// bins near the measured range, less the smear of the resolution, and how many
// bins are strong.
func Extent(l *multi.Look) (metres float64, bins int) {
	if l.Bin <= 0 || len(l.Power) == 0 {
		return 0, 0
	}
	w := int(reach / l.Bin)
	lo, hi := max(0, int(l.RefBin)-w), min(len(l.Power)-1, int(l.RefBin)+w)
	first, last := -1, -1
	for i := lo; i <= hi; i++ {
		if l.Power[i] > strong*l.Noise {
			if first < 0 {
				first = i
			}
			last = i
			bins++
		}
	}
	if bins == 0 {
		return 0, 0
	}
	return max(0, float64(last-first+1)*l.Bin-l.Resolution), bins
}

func (Stub) Summarize(looks []multi.Look) multi.Summary {
	s := multi.Empty(len(looks))
	if len(looks) == 0 {
		return s
	}
	s.NoiseProb = make([]float64, len(looks))
	var ext []float64
	strongs := make([]int, len(looks))
	best, res, end := 0.0, 0.0, 0.0 // largest extent, resolution, and how near to end-on it was seen
	lo, hi := 180.0, 0.0
	for i := range looks {
		l := &looks[i]
		m, n := Extent(l)
		strongs[i] = n
		if n == 0 {
			continue
		}
		ext = append(ext, m)
		a := l.Folded()
		lo, hi = min(lo, a), max(hi, a)
		if m >= best {
			best, res = m, l.Resolution
		}
		end = max(end, math.Abs(math.Cos(a*math.Pi/180)))
	}
	med := 0
	if k := slices.Clone(strongs); len(k) > 0 {
		slices.Sort(k)
		med = k[len(k)/2]
	}
	for i, n := range strongs {
		switch {
		case n == 0 && med >= 3:
			s.NoiseProb[i] = 0.85
		case n == 0:
			s.NoiseProb[i] = 0.6
		case n < 3:
			s.NoiseProb[i] = 0.2
		default:
			s.NoiseProb[i] = 0.03
		}
	}
	if len(ext) == 0 {
		return s
	}
	s.Span = hi - lo
	s.Length = max(best, res)
	// Seen only from the side, the thing may be much longer than it looked.
	s.LengthSigma = math.Hypot(res, 0.12*s.Length) + (1-end)*0.6*s.Length
	s.ClassLL = make([]float64, len(class.All))
	for i, c := range class.All {
		sd := math.Hypot(s.LengthSigma, 0.13*c.Length)
		z := (s.Length - c.Length) / sd
		s.ClassLL[i] = -0.5*z*z - math.Log(sd)
	}
	return s
}

// Same is how well the lengths agree, against lengths of two things nearby.
func (Stub) Same(a, b *multi.Summary) float64 {
	if math.IsNaN(a.Length) || math.IsNaN(b.Length) {
		return 0
	}
	d := a.Length - b.Length
	one := math.Hypot(a.LengthSigma, b.LengthSigma)
	two := math.Hypot(one, 0.6*(a.Length+b.Length)/2)
	g := func(x, s float64) float64 { return -0.5*x*x/(s*s) - math.Log(s) }
	return max(-3, min(3, g(d, one)-g(d, two)))
}
