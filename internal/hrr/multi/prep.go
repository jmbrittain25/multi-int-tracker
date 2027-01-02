package multi

import "math"

// Target is what one look shows of its target: where in the chip it lies, its
// power above the noise, and how long it is on the line of sight.
type Target struct {
	OK          bool
	First, Last int // bins that hold the target
	Peak        int // the strongest bin
	// Clean is the power above the mean noise in every bin of the chip, m² per
	// bin, zero where a bin is not above it or lies outside First to Last.
	Clean    []float64
	Total    float64 // the sum of Clean
	Centroid float64 // bin, weighted by Clean
	// Extent is the length of the target on the line of sight (slant range),
	// metres, with the blur of the ends taken off and divided by the share that
	// shows at its SNR. Its errors are as shares: LogSigma is one sigma of its
	// logarithm, and Floor the least it can tell (metres), for the smallest.
	Extent, LogSigma, Floor float64
	ExtentSigma             float64 // one sigma in metres, at the extent measured

	// How much it looks like noise.
	PeakSNR   float64 // dB, strongest bin over the mean noise
	Inside    int     // bins from First to Last well above the noise
	Outside   int     // bins elsewhere in the chip well above the noise
	Flat      float64 // geometric over arithmetic mean of power from First to Last: 1 is flat
	PeakShare float64 // share of the power above noise within one resolution of the peak
}

// Detector settings. A bin of three averaged intervals of noise alone is above
// 5 times its mean about once in 25,000.
const (
	strong   = 5.0  // times the mean noise: well above it
	sidelobe = 1e-3 // of the peak: a Taylor window keeps side lobes 35 dB down
	gapLeast = 3    // bins without echo that may always lie within one target
	gapShare = 0.5  // and more, as a share of what was found so far
	gapMost  = 60.0 // metres, at most
)

// gapMetres are lengths without an echo that may lie within one target, by
// mode: parts of vehicles, of aircraft (wings, tail and engines) and of ships.
var gapMetres = [4]float64{5, 30, 15, 5}

// modeIndex is 0 ground, 1 maritime, 2 air and 3 anything else.
func modeIndex(m string) int {
	switch m {
	case "ground":
		return 0
	case "maritime":
		return 1
	case "air":
		return 2
	}
	return 3
}

// What the ends under the noise leave of the extent of a box, as a share, by
// mode (ground, maritime, air) and peak SNR, and one sigma of its logarithm:
// medians on seed 3 (dev3), against the true sizes at the estimated aspect.
// Weak targets show little; aircraft show less than their box, as wing tips are
// weak. scripts/multilook/fit_classic.py makes these numbers.
var (
	shareSNR = [9]float64{8, 12, 16, 20, 24, 28, 32, 38, 45}
	shareMid = [3][9]float64{
		{0.223, 0.378, 0.503, 0.546, 0.512, 0.4, 0.647, 0.756, 0.81},
		{0.203, 0.34, 0.414, 0.496, 0.664, 0.778, 0.805, 0.808, 0.786},
		{0.286, 0.397, 0.449, 0.477, 0.479, 0.44, 0.415, 0.415, 0.365},
	}
	shareLog = [3][9]float64{
		{1.565, 0.83, 0.569, 0.517, 0.802, 1.215, 1.043, 0.189, 0.23},
		{1.553, 0.892, 0.561, 0.421, 0.313, 0.14, 0.107, 0.101, 0.127},
		{1.022, 0.373, 0.285, 0.243, 0.282, 0.92, 1.036, 0.507, 0.803},
	}
)

// shown is the share of the extent that shows, and one sigma of its logarithm.
func shown(mode int, snr float64) (share, sdLog float64) {
	if mode > 2 {
		mode = 0
	}
	x := clamp(snr, shareSNR[0], shareSNR[8])
	k := 0
	for k < 7 && x > shareSNR[k+1] {
		k++
	}
	f := (x - shareSNR[k]) / (shareSNR[k+1] - shareSNR[k])
	return shareMid[mode][k]*(1-f) + shareMid[mode][k+1]*f, max(0.1, shareLog[mode][k]*(1-f)+shareLog[mode][k+1]*f)
}

// Prepare finds the target in a look: the bins well above noise around the
// strongest, across small gaps.
func Prepare(l *Look) Target {
	t := Target{Peak: -1}
	p, n := l.Power, l.Noise
	if len(p) == 0 || !(n > 0) || !(l.Bin > 0) {
		return t
	}
	top := 0
	for i, v := range p {
		if v > p[top] {
			top = i
		}
	}
	t.Peak = top
	t.PeakSNR = 10 * math.Log10(p[top]/n)
	least := max(strong*n, p[top]*sidelobe)
	if p[top] <= least {
		return t
	}
	res := l.Resolution
	if !(res > 0) {
		res = 2 * l.Bin
	}
	most := max(gapLeast, int(gapMost/l.Bin))
	least0 := max(gapLeast, int(gapMetres[modeIndex(l.Mode)]/l.Bin))
	gap := func(first, last int) int {
		return min(most, max(least0, int(gapShare*float64(last-first+1))))
	}
	// Grow both ways in turn, so that the gap that is allowed follows what was found.
	first, last := top, top
	lo, hi := top-1, top+1
	for lo >= 0 || hi < len(p) {
		grew := false
		if lo >= 0 && first-lo <= gap(first, last) {
			if p[lo] > least {
				first = lo
			}
			lo--
			grew = true
		}
		if hi < len(p) && hi-last <= gap(first, last) {
			if p[hi] > least {
				last = hi
			}
			hi++
			grew = true
		}
		if !grew {
			break
		}
	}
	t.OK, t.First, t.Last = true, first, last
	t.Clean = make([]float64, len(p))
	var m, logs float64
	for i, v := range p {
		if v > strong*n {
			if i >= first && i <= last {
				t.Inside++
			} else {
				t.Outside++
			}
		}
		if i >= first && i <= last {
			c := max(0, v-n)
			t.Clean[i] = c
			t.Total += c
			m += c * float64(i)
			logs += math.Log(max(v, 1e-3*n))
		}
	}
	k := float64(last - first + 1)
	mean := 0.0
	for _, v := range p[first : last+1] {
		mean += v
	}
	mean /= k
	t.Flat = math.Exp(logs/k) / mean
	if t.Total > 0 {
		t.Centroid = m / t.Total
	} else {
		t.Centroid = float64(top)
	}
	near := 0.0
	w := max(1, int(math.Ceil(res/l.Bin/2)))
	for i := max(first, top-w); i <= min(last, top+w); i++ {
		near += t.Clean[i]
	}
	t.PeakShare = near / max(t.Total, 1e-30)

	// The ends of a lone scatterer of power P show where P·g(x) > least, g the
	// response of the window, so that far past the true end on either side.
	blur := func(at, dir int) float64 {
		end := 0.0
		for j := range max(1, int(math.Ceil(res/l.Bin))) {
			if i := at + dir*j; i >= first && i <= last {
				end = max(end, p[i])
			}
		}
		r := end / least
		if r <= 1 {
			return 0
		}
		return res * math.Sqrt(math.Log(r)/(4*math.Ln2))
	}
	raw := float64(last-first) * l.Bin
	e := max(0, raw-blur(first, 1)-blur(last, -1))
	// Ends under the noise make targets look shorter, and more so when weak.
	share, sd := shown(modeIndex(l.Mode), t.PeakSNR)
	t.Extent = e / share
	t.LogSigma = sd
	t.Floor = math.Sqrt(sq(0.5*res)+sq(l.Bin)/6) / share
	t.Extent = max(t.Extent, t.Floor)
	t.ExtentSigma = math.Hypot(t.Floor, sd*t.Extent)
	return t
}

// Ground is metres on the ground for each bin, at this grazing angle.
func (l *Look) Ground() float64 {
	return l.Bin / math.Cos(clamp(l.Grazing, 0, 80)*math.Pi/180)
}

func sq(x float64) float64 { return x * x }

func clamp(x, lo, hi float64) float64 { return max(lo, min(hi, x)) }
