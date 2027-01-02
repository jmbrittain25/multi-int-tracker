package multi

import "math"

// Seen from well off the beam, range runs along the body: a profile then shows
// where along the body the strong parts lie. Which end is the nose follows from
// the course (aspect under 90: the nose is nearest). Each class has a few
// layouts and each member its own strengths, so the layout is a little of who
// it is.

const (
	layoutBins  = 40
	layoutHalf  = 0.8 // of the length, either side of the middle
	layoutCos   = 0.5 // looks within 60 degrees of the nose or the tail
	layoutShift = 4   // bins that a profile may move to fit the others
)

// alongBody puts one look's power above noise on the grid along the body, in
// shares of length from the middle, as a sum of one.
func alongBody(l *Look, t *Target, length float64) []float64 {
	c := math.Cos(l.Aspect * math.Pi / 180)
	if !t.OK || math.Abs(c) < layoutCos || !(length > 0) {
		return nil
	}
	o := make([]float64, layoutBins)
	g := l.Ground()
	step := 2 * layoutHalf * length / layoutBins
	mid := float64(t.First+t.Last) / 2
	for k := t.First; k <= t.Last; k++ {
		v := t.Clean[k]
		if v <= 0 {
			continue
		}
		// Range s from the middle of what is seen is -x·cos θ (the width is left out).
		a := -(float64(k) - 0.5 - mid) * g / c
		b := -(float64(k) + 0.5 - mid) * g / c
		lo, hi := min(a, b)/step+layoutBins/2, max(a, b)/step+layoutBins/2
		for j := max(0, int(math.Floor(lo))); j <= int(hi) && j < layoutBins; j++ {
			if w := min(hi, float64(j+1)) - max(lo, float64(j)); w > 0 {
				o[j] += v * w / (hi - lo)
			}
		}
	}
	s := 0.0
	for _, v := range o {
		s += v
	}
	if s <= 0 {
		return nil
	}
	for j := range o {
		o[j] /= s
	}
	return o
}

// layout is the mean of the looks along the body, each moved a little to fit the
// rest, and how many looks went in.
func layout(looks []Look, ts []Target, length float64, keep []float64) ([]float64, int) {
	var rows [][]float64
	var ws []float64
	for i := range looks {
		if keep != nil && keep[i] < 0.5 {
			continue
		}
		if r := alongBody(&looks[i], &ts[i], length); r != nil {
			rows = append(rows, r)
			ws = append(ws, math.Abs(math.Cos(looks[i].Aspect*math.Pi/180))*min(1, max(0.2, (ts[i].PeakSNR-10)/20)))
		}
	}
	if len(rows) == 0 {
		return nil, 0
	}
	best := 0
	for k := range ws {
		if ws[k] > ws[best] {
			best = k
		}
	}
	mean := append([]float64(nil), rows[best]...)
	for range 2 {
		next := make([]float64, layoutBins)
		tw := 0.0
		for k, r := range rows {
			d := bestShift(r, mean, layoutShift)
			for j := range r {
				if jj := j + d; jj >= 0 && jj < layoutBins {
					next[jj] += ws[k] * r[j]
				}
			}
			tw += ws[k]
		}
		for j := range next {
			next[j] /= tw
		}
		mean = next
	}
	return mean, len(rows)
}

// bestShift is how far to move a to fit b best.
func bestShift(a, b []float64, most int) int {
	best, at := math.Inf(-1), 0
	for d := -most; d <= most; d++ {
		c := 0.0
		for j := range a {
			if jj := j + d; jj >= 0 && jj < len(b) {
				c += a[j] * b[jj]
			}
		}
		if c > best {
			best, at = c, d
		}
	}
	return at
}

// corrShift is the largest correlation (Pearson) of two rows over small shifts.
func corrShift(a, b []float64, most int) float64 {
	best := -1.0
	for d := -most; d <= most; d++ {
		var sa, sb, saa, sbb, sab, n float64
		for j := range a {
			jj := j + d
			if jj < 0 || jj >= len(b) {
				continue
			}
			x, y := a[j], b[jj]
			sa, sb, saa, sbb, sab, n = sa+x, sb+y, saa+x*x, sbb+y*y, sab+x*y, n+1
		}
		if n < 3 {
			continue
		}
		va, vb := saa-sa*sa/n, sbb-sb*sb/n
		if va <= 0 || vb <= 0 {
			continue
		}
		best = max(best, (sab-sa*sb/n)/math.Sqrt(va*vb))
	}
	return best
}
