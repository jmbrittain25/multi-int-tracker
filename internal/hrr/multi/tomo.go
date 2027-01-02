package multi

import (
	"math"
	"sort"
)

// A range profile is the projection of the target's reflection onto the line of
// sight. Many of them from different aspects give an image in the frame of the
// body by filtered back-projection, as in tomography: each profile is filtered
// (a ramp in frequency) and smeared back across the image along its aspect. Only
// range is known, so where each profile lies on its line is found by aligning it
// with the projection of the image so far. Few looks over a narrow span of
// aspect give streaks, not an image: then there is none.

const (
	tomoCells    = 48
	tomoLeast    = 20.0 // degrees of lines of sight that must be covered
	tomoLooks    = 3
	tomoRounds   = 3    // of alignment
	tomoSupport  = 0.45 // of the peak: cells that hold the target (streaks of few looks reach less)
	tomoScatter  = 0.35 // of the peak: a main scatterer is a local top above it
	tomoScatters = 6
)

// image is a picture of the target from above, x along the body to the nose and
// y to the right side, metres from its middle.
type image struct {
	ok            bool
	coverage      float64 // degrees of lines of sight covered, of 180
	n             int
	cell          float64
	v             []float64 // [iy*n+ix], above zero
	length, width float64
	scatters      [][3]float64 // x, y, share of the peak
	used          int
}

func (m *image) at(x, y float64) float64 {
	fx := x/m.cell + float64(m.n)/2 - 0.5
	fy := y/m.cell + float64(m.n)/2 - 0.5
	ix, iy := int(math.Floor(fx)), int(math.Floor(fy))
	if ix < 0 || iy < 0 || ix+1 >= m.n || iy+1 >= m.n {
		return 0
	}
	dx, dy := fx-float64(ix), fy-float64(iy)
	v := m.v
	n := m.n
	return (1-dx)*(1-dy)*v[iy*n+ix] + dx*(1-dy)*v[iy*n+ix+1] + (1-dx)*dy*v[(iy+1)*n+ix] + dx*dy*v[(iy+1)*n+ix+1]
}

// coverage is how many degrees of the 180 of lines of sight the aspects cover,
// counting each look as a few degrees wide.
func coverage(aspects []float64) float64 {
	if len(aspects) == 0 {
		return 0
	}
	a := make([]float64, len(aspects))
	for i, v := range aspects {
		a[i] = math.Mod(math.Mod(v, 180)+180, 180)
	}
	sort.Float64s(a)
	gap := a[0] + 180 - a[len(a)-1]
	for i := 1; i < len(a); i++ {
		gap = max(gap, a[i]-a[i-1])
	}
	return 180 - gap
}

// onGrid spreads a look's power above noise on a line of cells of size h, with
// the middle of the line at bin ref: area is kept, whatever the bins.
func onGrid(l *Look, t *Target, ref, h float64, m int) []float64 {
	o := make([]float64, m)
	g := l.Ground()
	for k := t.First; k <= t.Last; k++ {
		v := t.Clean[k]
		if v <= 0 {
			continue
		}
		lo := (float64(k)-0.5-ref)*g/h + float64(m)/2
		hi := (float64(k)+0.5-ref)*g/h + float64(m)/2
		for j := max(0, int(math.Floor(lo))); j <= int(hi) && j < m; j++ {
			if w := min(hi, float64(j+1)) - max(lo, float64(j)); w > 0 {
				o[j] += v * w / (hi - lo)
			}
		}
	}
	s := 0.0
	for _, v := range o {
		s += v
	}
	if s > 0 {
		for j := range o {
			o[j] /= s
		}
	}
	return o
}

// ramp filters a line of cells of size h (Ram-Lak, in space).
func ramp(q []float64, h float64) []float64 {
	m := len(q)
	k := make([]float64, m)
	k[0] = 1 / (4 * h * h)
	for j := 1; j < m; j += 2 {
		k[j] = -1 / (float64(j*j) * math.Pi * math.Pi * h * h)
	}
	o := make([]float64, m)
	for i := range q {
		if q[i] == 0 {
			continue
		}
		for j := range o {
			d := i - j
			if d < 0 {
				d = -d
			}
			o[j] += q[i] * k[d] * h
		}
	}
	return o
}

// Tomogram makes an image from looks whose targets were found, about size metres long.
func tomogram(looks []Look, ts []Target, size float64, keep []float64) image {
	var idx []int
	var asp []float64
	for i := range looks {
		if ts[i].OK && !math.IsNaN(looks[i].Aspect) && (keep == nil || keep[i] > 0.5) {
			idx = append(idx, i)
			asp = append(asp, looks[i].Aspect)
		}
	}
	im := image{coverage: coverage(asp), used: len(idx)}
	if len(idx) < tomoLooks || im.coverage < tomoLeast {
		return im
	}
	R := 0.0
	for _, i := range idx {
		R = max(R, ts[i].Extent/math.Cos(clamp(looks[i].Grazing, 0, 80)*math.Pi/180))
	}
	R = 0.6*max(R, size) + 2*looks[idx[0]].Resolution
	n := tomoCells
	h := 2 * R / float64(n)
	m := 2*int(math.Ceil(R*math.Sqrt2/h)) + 1
	im.n, im.cell = n, h
	// Weights by the share of lines of sight each look stands for.
	w := make([]float64, len(idx))
	for k := range idx {
		a := math.Mod(math.Mod(asp[k], 180)+180, 180)
		left, right := 15.0, 15.0
		for j := range idx {
			if j == k {
				continue
			}
			b := math.Mod(math.Mod(asp[j], 180)+180, 180)
			d := math.Mod(b-a+360, 180)
			if d > 0 {
				right = min(right, d/2)
			}
			if d := math.Mod(a-b+360, 180); d > 0 {
				left = min(left, d/2)
			}
		}
		w[k] = (left + right) * math.Pi / 180
	}
	refs := make([]float64, len(idx))
	for k, i := range idx {
		refs[k] = ts[i].Centroid
	}
	xs := make([]float64, n)
	for j := range xs {
		xs[j] = (float64(j) + 0.5 - float64(n)/2) * h
	}
	img := make([]float64, n*n)
	for round := range tomoRounds {
		for j := range img {
			img[j] = 0
		}
		for k, i := range idx {
			q := ramp(onGrid(&looks[i], &ts[i], refs[k], h, m), h)
			sn, cs := math.Sincos(asp[k] * math.Pi / 180)
			for iy, y := range xs {
				for ix, x := range xs {
					s := -(x*cs+y*sn)/h + float64(m)/2 - 0.5
					j := int(math.Floor(s))
					if j < 0 || j+1 >= m {
						continue
					}
					f := s - float64(j)
					img[iy*n+ix] += w[k] * ((1-f)*q[j] + f*q[j+1])
				}
			}
		}
		if round == tomoRounds-1 {
			break
		}
		// Align each profile with the projection of the image on its line.
		for k, i := range idx {
			sn, cs := math.Sincos(asp[k] * math.Pi / 180)
			p := make([]float64, m)
			for iy, y := range xs {
				for ix, x := range xs {
					if v := img[iy*n+ix]; v > 0 {
						j := int(-(x*cs+y*sn)/h + float64(m)/2)
						if j >= 0 && j < m {
							p[j] += v
						}
					}
				}
			}
			q := onGrid(&looks[i], &ts[i], refs[k], h, m)
			most := max(2, int(0.15*R/h))
			best, at := math.Inf(-1), 0
			for d := -most; d <= most; d++ {
				c := 0.0
				for j := range q {
					if jj := j + d; jj >= 0 && jj < m {
						c += q[j] * p[jj]
					}
				}
				if c > best {
					best, at = c, d
				}
			}
			// The profile moves by at cells on the ground: bins of the look.
			refs[k] -= float64(at) * h / looks[i].Ground()
		}
	}
	top := 0.0
	for j, v := range img {
		img[j] = max(v, 0)
		top = max(top, img[j])
	}
	if top <= 0 {
		return im
	}
	im.v, im.ok = img, true
	x0, x1, y0, y1 := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
	for iy := range n {
		for ix := range n {
			v := img[iy*n+ix]
			if v >= tomoSupport*top {
				x0, x1 = min(x0, xs[ix]), max(x1, xs[ix])
				y0, y1 = min(y0, xs[iy]), max(y1, xs[iy])
			}
			if v >= tomoScatter*top && ix > 0 && iy > 0 && ix < n-1 && iy < n-1 {
				local := true
				for dy := -1; dy <= 1 && local; dy++ {
					for dx := -1; dx <= 1; dx++ {
						if (dx != 0 || dy != 0) && img[(iy+dy)*n+ix+dx] > v {
							local = false
							break
						}
					}
				}
				if local {
					im.scatters = append(im.scatters, [3]float64{xs[ix], xs[iy], v / top})
				}
			}
		}
	}
	im.length, im.width = x1-x0+h, y1-y0+h
	sort.Slice(im.scatters, func(a, b int) bool { return im.scatters[a][2] > im.scatters[b][2] })
	if len(im.scatters) > tomoScatters {
		im.scatters = im.scatters[:tomoScatters]
	}
	return im
}

const (
	embedX = 24
	embedY = 8
)

// embed samples the image on a grid scaled to the target's length and width,
// less its mean and of unit norm, for comparing two images.
func (m *image) embed(length, width float64) []float32 {
	if !m.ok || !(length > 0) {
		return nil
	}
	wd := max(width, 0.12*length, 1.5)
	o := make([]float64, embedX*embedY)
	for iy := range embedY {
		y := ((float64(iy)+0.5)/embedY - 0.5) * 1.4 * wd
		for ix := range embedX {
			x := ((float64(ix)+0.5)/embedX - 0.5) * 1.4 * length
			o[iy*embedX+ix] = m.at(x, y)
		}
	}
	return unit(o)
}

// unit takes the mean off and scales to a norm of one; nil if nothing is left.
func unit(v []float64) []float32 {
	mean := 0.0
	for _, x := range v {
		mean += x
	}
	mean /= float64(len(v))
	n := 0.0
	for _, x := range v {
		n += sq(x - mean)
	}
	if n <= 0 {
		return nil
	}
	n = math.Sqrt(n)
	o := make([]float32, len(v))
	for i, x := range v {
		o[i] = float32((x - mean) / n)
	}
	return o
}

// imageCorr is the correlation of two embedded images, also with one mirrored
// left to right: ships are much the same on both sides.
func imageCorr(a, b []float32) float64 {
	if len(a) != embedX*embedY || len(b) != len(a) {
		return math.NaN()
	}
	var c, cm float64
	for iy := range embedY {
		for ix := range embedX {
			c += float64(a[iy*embedX+ix]) * float64(b[iy*embedX+ix])
			cm += float64(a[iy*embedX+ix]) * float64(b[(embedY-1-iy)*embedX+ix])
		}
	}
	return max(c, cm)
}
