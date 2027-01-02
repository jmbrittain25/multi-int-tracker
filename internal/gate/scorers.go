package gate

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Oracle knows the truth, and stands in for a scorer of a chosen quality: it
// calls a share Catch of the noise noise, and a share Lose of the true
// detections too. Which ones is fixed by the ID of the detection and the seed,
// so that runs repeat. It is for studies only: what a gate of that quality
// would be worth.
type Oracle struct {
	IsNoise func(d *feed.Detection) bool `json:"-"` // the truth
	Catch   float64
	Lose    float64
	Seed    uint64
	// Share is the share of noise where it runs. Its Prob is then calibrated:
	// the share of noise among what it calls noise, and among what it does not.
	Share float64
}

func (o *Oracle) Name() string { return fmt.Sprintf("oracle catch=%g lose=%g", o.Catch, o.Lose) }

// Flags says whether the oracle calls d noise.
func (o *Oracle) Flags(d *feed.Detection) bool {
	u := unit(o.Seed, d.ID)
	if o.IsNoise(d) {
		return u < o.Catch
	}
	return u < o.Lose
}

// Prob is the share of noise among the detections that get the same answer.
func (o *Oracle) Prob(d *feed.Detection) float64 {
	flagged, rest := o.probs()
	if o.Flags(d) {
		return flagged
	}
	return rest
}

func (o *Oracle) probs() (flagged, rest float64) {
	pi := min(max(o.Share, 1e-6), 1-1e-6)
	a, b := o.Catch*pi, o.Lose*(1-pi)
	c, e := (1-o.Catch)*pi, (1-o.Lose)*(1-pi)
	return a / max(a+b, 1e-300), c / max(c+e, 1e-300)
}

// Prior is the share of noise it is calibrated for.
func (o *Oracle) Prior(*feed.Detection) float64 { return o.Share }

// Threshold lies between its two answers, so that the gate drops exactly what
// it calls noise.
func (o *Oracle) Threshold() float64 {
	flagged, rest := o.probs()
	return (flagged + rest) / 2
}

// unit is a number in [0, 1) from a seed and a name, the same on every run.
func unit(seed uint64, id string) float64 {
	h := fnv.New64a()
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], seed)
	h.Write(b[:])
	h.Write([]byte(id))
	x := h.Sum64()
	// Mix the bits (splitmix64's finaliser), as FNV leaves the high bits weak.
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return float64(x>>11) / (1 << 53)
}

// SNR is what the radar already knows without any profile: the strength of the
// echo over the noise, in each search mode. It is a logistic regression on SNR
// in tens of dB and its square, one for each mode.
type SNR struct {
	Modes map[string][3]float64 `json:"modes"` // weights of 1, SNR/10 and (SNR/10)²
	// Shares are the shares of noise in the data it was fitted on, by mode, and
	// Share that of all.
	Shares map[string]float64 `json:"priors"`
	Share  float64            `json:"prior"`
}

func (s *SNR) Name() string { return "snr" }

// Prior is the share of noise in the mode of d that it was fitted on.
func (s *SNR) Prior(d *feed.Detection) float64 {
	if v, ok := s.Shares[d.Mode]; ok {
		return v
	}
	return s.Share
}

func (s *SNR) Prob(d *feed.Detection) float64 {
	w, ok := s.Modes[d.Mode]
	if !ok {
		return s.Share
	}
	x := d.SNR / 10
	return 1 / (1 + math.Exp(-(w[0] + w[1]*x + w[2]*x*x)))
}

// FitSNR fits the model on detections with known answers.
func FitSNR(ds []*feed.Detection, noise []bool) *SNR {
	s := &SNR{Modes: map[string][3]float64{}, Shares: map[string]float64{}}
	xs, ys := map[string][][]float64{}, map[string][]bool{}
	bad := map[string]int{}
	for i, d := range ds {
		x := d.SNR / 10
		xs[d.Mode] = append(xs[d.Mode], []float64{1, x, x * x})
		ys[d.Mode] = append(ys[d.Mode], noise[i])
		if noise[i] {
			bad[d.Mode]++
		}
	}
	all := 0
	for m := range xs {
		w := Logistic(xs[m], ys[m], 1)
		s.Modes[m] = [3]float64{w[0], w[1], w[2]}
		s.Shares[m] = float64(bad[m]) / float64(len(xs[m]))
		all += bad[m]
	}
	s.Share = float64(all) / float64(max(1, len(ds)))
	return s
}

// Logistic fits weights w so that 1/(1+exp(-w·x)) is the chance of y, by
// Newton's method with a penalty ridge·|w|² (leave a column of ones in x for
// the offset).
func Logistic(x [][]float64, y []bool, ridge float64) []float64 {
	if len(x) == 0 {
		return nil
	}
	k := len(x[0])
	w := make([]float64, k)
	for range 50 {
		h := make([][]float64, k)
		g := make([]float64, k)
		for i := range h {
			h[i] = make([]float64, k)
			h[i][i] = ridge
			g[i] = -ridge * w[i]
		}
		for j, r := range x {
			z := 0.0
			for i := range k {
				z += w[i] * r[i]
			}
			p := 1 / (1 + math.Exp(-z))
			t := 0.0
			if y[j] {
				t = 1
			}
			v := p * (1 - p)
			for a := range k {
				g[a] += (t - p) * r[a]
				for b := range k {
					h[a][b] += v * r[a] * r[b]
				}
			}
		}
		d := solve(h, g)
		big := 0.0
		for i := range d {
			w[i] += d[i]
			big = max(big, math.Abs(d[i]))
		}
		if big < 1e-8 {
			break
		}
	}
	return w
}

// solve finds x with a x = b for a symmetric positive a (Gauss, no pivoting).
func solve(a [][]float64, b []float64) []float64 {
	n := len(b)
	for i := range n {
		for j := i + 1; j < n; j++ {
			f := a[j][i] / a[i][i]
			for k := i; k < n; k++ {
				a[j][k] -= f * a[i][k]
			}
			b[j] -= f * b[i]
		}
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		x[i] = b[i]
		for k := i + 1; k < n; k++ {
			x[i] -= a[i][k] * x[k]
		}
		x[i] /= a[i][i]
	}
	return x
}
