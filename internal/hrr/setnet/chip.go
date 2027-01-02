package setnet

import (
	"math"
	"sort"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// The chip of a look is what the nets read of its profile: the power above
// noise along the line of sight, in metres from the centroid of what stood out,
// at three fixed scales. It must be made as scripts/multilook/data.py makes it;
// chip_test.go checks that the two agree.
const (
	Cells     = 64
	Channels  = 2 * len(scales)
	NScalar   = 13
	threshold = 4.6   // times the mean noise in one bin
	reach     = 200.0 // metres from the measured range
	minRatio  = 0.1   // floor of the power over noise, before the log
)

// scales are metres a cell: fine (24 m in all), middle (96 m) and coarse (384 m).
var scales = [3]float64{0.375, 1.5, 6.0}

// Chip makes the chip of a look, channel after channel, and gives the measured
// extent in metres (0 if nothing stood out).
func Chip(l *multi.Look) (chip []float32, extent float64) {
	chip = make([]float32, Channels*Cells)
	n := len(l.Power)
	if n == 0 || !(l.Noise > 0) || !(l.Bin > 0) {
		return chip, 0
	}
	r := make([]float64, n)
	pos := make([]float64, n)
	for i, p := range l.Power {
		r[i] = p / l.Noise
		pos[i] = (float64(i) - l.RefBin) * l.Bin
	}
	first, last := -1, -1
	for i := range r {
		if r[i] > threshold && math.Abs(pos[i]) <= reach {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	lo, hi, c := 0.0, 0.0, 0.0
	if first >= 0 {
		lo, hi = pos[first], pos[last]
		num, den := 0.0, 0.0
		for i := first; i <= last; i++ {
			if r[i] > threshold && math.Abs(pos[i]) <= reach {
				num += pos[i] * (r[i] - 1)
				den += r[i] - 1
			}
		}
		c = num / den
		extent = hi - lo + l.Bin
	}
	margin := 2*l.Resolution + 0.1*(hi-lo)
	edges := make([]float64, n+1)
	cum := make([]float64, n+1)
	for i := range n + 1 {
		edges[i] = (float64(i) - 0.5 - l.RefBin) * l.Bin
	}
	for i := range n {
		g := 0.0
		if pos[i] >= lo-margin && pos[i] <= hi+margin {
			g = r[i] - 1
		}
		cum[i+1] = cum[i] + g*l.Bin
	}
	var mean [Cells]float64
	for s, w := range scales {
		prev := interp(c-Cells/2*w, edges, cum)
		top := 0.0
		for k := range Cells {
			next := interp(c+float64(k+1-Cells/2)*w, edges, cum)
			mean[k] = 1 + (next-prev)/w
			prev = next
			top = max(top, mean[k]-1)
		}
		for k := range Cells {
			chip[2*s*Cells+k] = float32(math.Log10(max(mean[k], minRatio)))
			if top > 0 {
				chip[(2*s+1)*Cells+k] = float32(max(mean[k]-1, 0) / top)
			}
		}
	}
	return chip, extent
}

// interp is numpy's interp: piecewise linear, flat beyond the ends.
func interp(x float64, xp, fp []float64) float64 {
	n := len(xp)
	if x <= xp[0] {
		return fp[0]
	}
	if x >= xp[n-1] {
		return fp[n-1]
	}
	j := sort.SearchFloat64s(xp, x) // first xp[j] >= x
	if xp[j] == x {
		return fp[j]
	}
	j--
	slope := (fp[j+1] - fp[j]) / (xp[j+1] - xp[j])
	return slope*(x-xp[j]) + fp[j]
}

// Scalars are the numbers of a look that the nets read, before they normalise
// them, in the order of data.SCALARS.
func Scalars(l *multi.Look, extent float64) []float32 {
	f := l.Folded() * math.Pi / 180
	sig := l.AspectSigma
	if math.IsNaN(sig) || math.IsNaN(l.Aspect) {
		sig = 180
	}
	if math.IsNaN(l.Aspect) {
		f = math.Pi / 2
	}
	o := make([]float32, NScalar)
	o[0] = float32(math.Sin(f))
	o[1] = float32(math.Cos(f))
	o[2] = float32(min(sig, 180) / 90)
	o[3] = float32(l.Grazing / 45)
	o[4] = float32(math.Log2(l.Bandwidth / 150e6))
	o[5] = float32(l.RCS / 20)
	o[6] = float32(l.SNR / 20)
	o[7] = float32(math.Log10(l.Noise)) // dBsm / 10
	o[8] = float32(math.Log1p(math.Abs(l.RangeRate)) / 3)
	switch l.Mode {
	case "ground":
		o[9] = 1
	case "maritime":
		o[10] = 1
	case "air":
		o[11] = 1
	}
	o[12] = float32(math.Log1p(extent) / 3)
	return o
}
