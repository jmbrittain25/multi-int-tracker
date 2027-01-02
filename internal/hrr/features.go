package hrr

import "math"

// Features are what one look's profile says by classical measures. Metres are
// along the line of sight unless said otherwise. Each value that a tracker may
// take as a measurement has a variance beside it; NaN means not measured.
type Features struct {
	// Extent is how far the target reaches along the line of sight: from the
	// first to the last of its bins, less how far the brightest point near each
	// end spreads beyond itself (Overhang), so that a lone point has none. At
	// least 0.
	Extent, ExtentVar float64
	// Gain is the share of the true extent that Extent holds on average at
	// this SNR: a tracker with the length in its state takes Extent as a
	// measurement Gain·G(a, g)·L (see Shape) with variance ExtentVar.
	Gain float64
	// Spread is √12 times the standard deviation of the target's energy along
	// range, less the resolution: the length of an evenly bright target that
	// spreads its energy as far. It leans less on the ends than Extent.
	Spread float64
	// Length is the target's length from Extent and Aspect, by a box model (see
	// Projection). NaN if the aspect is unknown.
	Length, LengthVar float64
	// MinLength is what is known of the length without the aspect: the length
	// that Extent needs if the look showed as much of the target as looks
	// seldom do (its share at the aspect that shows the most, plus two
	// spreads) at the aspect where the box model reaches furthest. The true
	// length is shorter in a few percent of looks.
	MinLength, MinLengthVar float64

	// Peaks counts the bright points: bins that are the strongest within one
	// resolution cell and above noise (Above times its mean), within 10 dB of
	// the strongest. AllPeaks counts those within 30 dB.
	Peaks, AllPeaks int
	// PeakAt are the strongest three peaks' places, metres from the target's
	// first bin; NaN for peaks that are not there.
	PeakAt [3]float64
	// Spacing is metres between the strongest two peaks, Span between the
	// outermost of the strongest three. NaN with fewer peaks.
	Spacing, Span float64
	// TopShare is the share of the target's energy above noise within one
	// resolution cell of the strongest peak: 1 for a point.
	TopShare float64

	// Shape of the energy above noise along range, over the target's bins.
	Fill     float64 // share of the target's bins above noise
	Skew     float64 // third moment over σ³: positive when the brightest part is near the radar with a tail away
	Kurtosis float64 // fourth moment over σ⁴: 1.8 for an even box, 3 for a bell, more for one bright point
	Entropy  float64 // of the energy's shares over the target's bins, over log of their count: 1 is even
	Symmetry float64 // how alike the energy is to its mirror about its middle, 0 to 1
	TopSNR   float64 // dB of the strongest bin above the mean noise
	// Of the whole profile.
	PeakToMean float64 // dB of the strongest bin over the mean of all bins
	AboveShare float64 // share of all bins above noise
	Inside     float64 // share of all energy above noise that lies in the target's bins
	Flatness   float64 // entropy of all bins' power over log of their count: 1 is flat, as noise is
}

// Extract measures a look. It allocates nothing but the result.
func Extract(l *Look) Features {
	return extract(l, &Default)
}

func extract(l *Look, m *Model) Features {
	nan := math.NaN()
	f := Features{Extent: nan, ExtentVar: nan, Gain: nan, Spread: nan, Length: nan, LengthVar: nan, MinLength: nan, MinLengthVar: nan,
		PeakAt: [3]float64{nan, nan, nan}, Spacing: nan, Span: nan, TopShare: nan, Fill: nan, Skew: nan, Kurtosis: nan,
		Entropy: nan, Symmetry: nan, TopSNR: nan, PeakToMean: nan, AboveShare: nan, Inside: nan, Flatness: nan}
	if l.Empty() {
		return f
	}
	p, noise := l.Power, l.Noise
	n := l.Last - l.First + 1
	top := p[l.Top]
	f.TopSNR = 10 * math.Log10(top/noise)

	// The whole profile.
	var all, above, over float64
	for _, v := range p {
		all += v
		if v > Above*noise {
			above++
		}
		over += max(0, v-noise)
	}
	f.PeakToMean = 10 * math.Log10(top*float64(len(p))/all)
	f.AboveShare = above / float64(len(p))
	h := 0.0
	for _, v := range p {
		if q := v / all; q > 0 {
			h -= q * math.Log(q)
		}
	}
	f.Flatness = h / math.Log(float64(len(p)))

	// Moments of the target's energy above noise.
	var s, m1, inFill float64
	for i := l.First; i <= l.Last; i++ {
		c := max(0, p[i]-noise)
		s += c
		m1 += c * float64(i-l.First)
		if p[i] > Above*noise {
			inFill++
		}
	}
	f.Fill = inFill / float64(n)
	if over > 0 {
		f.Inside = s / over
	}
	if s > 0 {
		mu := m1 / s
		var m2, m3, m4, e float64
		for i := l.First; i <= l.Last; i++ {
			c := max(0, p[i]-noise)
			x := float64(i-l.First) - mu
			m2 += c * x * x
			m3 += c * x * x * x
			m4 += c * x * x * x * x
			if q := c / s; q > 0 {
				e -= q * math.Log(q)
			}
		}
		m2, m3, m4 = m2/s, m3/s, m4/s
		if m2 > 0 {
			f.Skew, f.Kurtosis = m3/math.Pow(m2, 1.5), m4/(m2*m2)
		} else {
			f.Skew, f.Kurtosis = 0, 1
		}
		f.Entropy = 0
		if n > 1 {
			f.Entropy = e / math.Log(float64(n))
		}
		sd := math.Sqrt(m2) * l.Bin
		f.Spread = max(0, math.Sqrt(12)*sd-l.Res)
		f.Symmetry = symmetry(p, noise, l.First, l.Last, float64(l.First)+mu)
	}

	// Extent and length.
	f.Extent = max(0, float64(l.Last-l.First)*l.Bin-Overhang(l, l.First, 1)-Overhang(l, l.Last, -1))
	f.ExtentVar = m.extentVar(l, f.Extent)
	f.Gain = m.Gain(l)
	f.MinLength, f.MinLengthVar = m.length(l, f.Extent, f.ExtentVar, math.NaN())
	if !math.IsNaN(l.Aspect) {
		f.Length, f.LengthVar = m.length(l, f.Extent, f.ExtentVar, l.Aspect)
	}

	// Peaks: the strongest bin within one resolution cell on either side.
	peaks(l, &f)
	return f
}

// Overhang is how far past its bright point an end of the target reaches above
// the threshold of Target, in metres: the end is the bin from, and the bright
// point the strongest within one resolution cell inwards (step 1 from the near
// end, -1 from the far end). A point whose power falls off as a bell of
// half-power width Res (as the radar's window makes it, near enough) stays
// above a level r times below its peak for Res/2·√(log₂ r) on either side.
func Overhang(l *Look, from, step int) float64 {
	least := max(Above*l.Noise, l.Power[l.Top]*Sidelobes)
	w := int(math.Ceil(l.Res / l.Bin))
	v := 0.0
	for i, k := from, 0; k <= w && i >= l.First && i <= l.Last; i, k = i+step, k+1 {
		v = max(v, l.Power[i])
	}
	if v <= least {
		return 0
	}
	return l.Res / 2 * math.Sqrt(math.Log2(v/least))
}

// symmetry compares the energy above noise at each distance before the middle
// with that after it: the sum of the products over the sum of the squares.
func symmetry(p []float64, noise float64, first, last int, mid float64) float64 {
	var num, den float64
	for i := first; i <= last; i++ {
		a := max(0, p[i]-noise)
		j := int(math.Round(2*mid - float64(i)))
		b := 0.0
		if j >= first && j <= last {
			b = max(0, p[j]-noise)
		}
		num += a * b
		den += a * a
	}
	if den <= 0 {
		return 0
	}
	return num / den
}

type peak struct {
	at int
	v  float64
}

// peaks finds the bright points of the target and fills in what Features says
// of them.
func peaks(l *Look, f *Features) {
	p := l.Power
	w := max(1, int(math.Round(l.Res/l.Bin)))
	least := max(Above*l.Noise, p[l.Top]*Sidelobes)
	strong := p[l.Top] / 10
	var best [3]peak // the strongest three, strongest first
	lo, hi := max(0, l.First-w), min(len(p)-1, l.Last+w)
	for i := l.First; i <= l.Last; i++ {
		v := p[i]
		if v <= least {
			continue
		}
		local := true
		for j := max(lo, i-w); j <= min(hi, i+w); j++ {
			if p[j] > v || p[j] == v && j < i {
				local = false
				break
			}
		}
		if !local {
			continue
		}
		f.AllPeaks++
		if v >= strong {
			f.Peaks++
		}
		for k := range best {
			if v > best[k].v {
				copy(best[k+1:], best[k:len(best)-1])
				best[k] = peak{i, v}
				break
			}
		}
	}
	lo2, hi2, got := math.Inf(1), math.Inf(-1), 0
	for k, b := range best {
		if b.v > 0 {
			x := float64(b.at-l.First) * l.Bin
			f.PeakAt[k], lo2, hi2, got = x, min(lo2, x), max(hi2, x), got+1
		}
	}
	if got >= 2 {
		f.Spacing = math.Abs(f.PeakAt[0] - f.PeakAt[1])
		f.Span = hi2 - lo2
	}
	// Energy within a cell of the strongest, of all the target's.
	var in, s float64
	for i := l.First; i <= l.Last; i++ {
		c := max(0, p[i]-l.Noise)
		s += c
		if i >= l.Top-w && i <= l.Top+w {
			in += c
		}
	}
	if s > 0 {
		f.TopShare = in / s
	}
}

// FeatureNames names the values of Vector, in order.
var FeatureNames = []string{
	"extent_m", "extent_sd_m", "spread_m", "length_m", "length_sd_m", "min_length_m", "min_length_sd_m",
	"peaks", "all_peaks", "peak1_m", "peak2_m", "peak3_m", "spacing_m", "span_m", "top_share",
	"fill", "skew", "kurtosis", "entropy", "symmetry", "top_snr_db",
	"peak_to_mean_db", "above_share", "inside", "flatness",
}

// Vector gives the features in the order of FeatureNames, as float32 for a
// model; NaN where not measured.
func (f *Features) Vector() []float32 {
	v := []float64{f.Extent, math.Sqrt(f.ExtentVar), f.Spread, f.Length, math.Sqrt(f.LengthVar), f.MinLength, math.Sqrt(f.MinLengthVar),
		float64(f.Peaks), float64(f.AllPeaks), f.PeakAt[0], f.PeakAt[1], f.PeakAt[2], f.Spacing, f.Span, f.TopShare,
		f.Fill, f.Skew, f.Kurtosis, f.Entropy, f.Symmetry, f.TopSNR,
		f.PeakToMean, f.AboveShare, f.Inside, f.Flatness}
	o := make([]float32, len(v))
	for i, x := range v {
		o[i] = float32(x)
	}
	return o
}
