package multi

import "math"

// The extent of a box on the line of sight is
//
//	E = (L|cos θ| + W|sin θ|)·cos el + H·sin el
//
// for aspect θ and grazing el. Looks from several sides give L and W; the
// height is taken as a share of the length (heightShare), as a few looks at low
// grazing cannot tell it. Each look's own bias (the ends that stay under the
// noise, worse when weak) is taken off in Prepare; what is left is in its sigma.

// heightShare is height over length, typical of the classes of each domain.
var heightShare = [3]float64{0.3, 0.17, 0.3}

// widthShare is a loose prior of width over length, so that looks from one side
// still give a width, with a wide sigma (widthDoubt, as a share of the length).
var widthShare = [3]float64{0.35, 0.15, 0.9}

const (
	widthDoubt = 0.3 // best of 0.15, 0.3, 0.6 and 1.2 on seed 3: looks tell the width poorly
	huberK     = 1.5
	modelShare = 0.06 // of the extent: what a box does not say of a real shape
)

// fit is a length and width fit to the extents of a set of looks.
type fit struct {
	ok     bool
	L, W   float64
	cov    [3]float64 // var L, cov LW, var W
	dom    int
	n      int     // looks used
	chi2   float64 // per degree of freedom, robust
	weight []float64
}

func (f *fit) coeffs(l *Look) (a, b float64) {
	el := clamp(l.Grazing, 0, 89) * math.Pi / 180
	th := l.Aspect * math.Pi / 180
	h := heightShare[max(0, f.dom)]
	return math.Abs(math.Cos(th))*math.Cos(el) + h*math.Sin(el), math.Abs(math.Sin(th)) * math.Cos(el)
}

// predict is the extent that the fit gives at a look's geometry.
func (f *fit) predict(l *Look) float64 {
	a, b := f.coeffs(l)
	return f.L*a + f.W*b
}

// predictSigma is one sigma of predict, from the fit alone.
func (f *fit) predictSigma(l *Look) float64 {
	a, b := f.coeffs(l)
	return math.Sqrt(max(0, a*a*f.cov[0]+2*a*b*f.cov[1]+b*b*f.cov[2]))
}

// aspectVar is the variance of the logarithm of the extent that the doubt of a
// look's aspect gives.
func (f *fit) aspectVar(l *Look) float64 {
	sa := math.Hypot(min(l.AspectSigma, 90), aspectLeast)
	if math.IsNaN(sa) {
		sa = 90
	}
	e0 := max(f.predict(l), 1e-3)
	v := 0.0
	m := *l
	for k, x := range ghX {
		m.Aspect = l.Aspect + x*sa
		v += ghW[k] * sq(math.Log(max(f.predict(&m), 1e-3)/e0))
	}
	return v
}

// logVar is the variance of the logarithm of a look's extent about the fit.
func (f *fit) logVar(l *Look, t *Target) float64 {
	p := max(f.predict(l), 1e-3)
	return sq(t.LogSigma) + sq(t.Floor/max(p, t.Floor)) + f.aspectVar(l) + sq(modelShare)
}

// fitExtent fits length and width to the extents of looks, robustly (Huber) and
// in logarithms, as errors of extents are shares, with each look's doubt of
// aspect. Length is at least the width on the ground and at sea; aircraft may be
// wider than long. keep weighs looks (nil: all alike).
func fitExtent(looks []Look, ts []Target, keep []float64) fit {
	f := fit{dom: domainOf(looks)}
	if f.dom < 0 {
		f.dom = 0
	}
	var idx []int
	for i := range looks {
		if ts[i].OK && !math.IsNaN(looks[i].Aspect) && (keep == nil || keep[i] > 0.05) {
			idx = append(idx, i)
		}
	}
	f.n = len(idx)
	if f.n == 0 {
		return f
	}
	// Start from the mean of lengths of single looks.
	var lens, sds []float64
	for _, i := range idx {
		l, s := OneLength(&looks[i], &ts[i])
		lens, sds = append(lens, l), append(sds, s)
	}
	L0, _ := Combined(lens, sds)
	if math.IsNaN(L0) {
		L0 = ts[idx[0]].Extent
	}
	L0 = max(L0, 0.5)
	rho := widthShare[f.dom]
	air := f.dom == 2
	f.L, f.W = L0, rho*L0
	f.weight = make([]float64, len(looks))
	// cost is the robust sum of squares with the priors, and the normal equations.
	type normal struct {
		A    [3]float64
		B    [2]float64
		cost float64
		chi  float64
	}
	eval := func(L, W float64, huber bool) normal {
		var o normal
		g := f
		g.L, g.W = L, W
		for _, i := range idx {
			l, t := &looks[i], &ts[i]
			a, b := g.coeffs(l)
			p := max(g.predict(l), 1e-3)
			v := g.logVar(l, t)
			r := math.Log(t.Extent) - math.Log(p)
			u := r / math.Sqrt(v)
			w := 1.0
			if huber && math.Abs(u) > huberK {
				w = huberK / math.Abs(u)
			}
			if keep != nil {
				w *= keep[i]
			}
			f.weight[i] = w
			o.chi += w * u * u
			if math.Abs(u) > huberK && huber {
				o.cost += huberK * (2*math.Abs(u) - huberK)
			} else {
				o.cost += u * u
			}
			ja, jb := a/p, b/p
			w /= v
			o.A[0] += w * ja * ja
			o.A[1] += w * ja * jb
			o.A[2] += w * jb * jb
			o.B[0] += w * ja * r
			o.B[1] += w * jb * r
		}
		// Priors: W near rho·L, and L not far from the start.
		tau := widthDoubt * max(L, 0.5)
		s0 := 3 * L0
		pm := [3]float64{rho*rho/(tau*tau) + 1/(s0*s0), -rho / (tau * tau), 1 / (tau * tau)}
		o.A[0] += pm[0]
		o.A[1] += pm[1]
		o.A[2] += pm[2]
		o.B[0] -= pm[0]*L + pm[1]*W - L0/(s0*s0)
		o.B[1] -= pm[1]*L + pm[2]*W
		o.cost += sq(W-rho*L)/(tau*tau) + sq(L-L0)/(s0*s0)
		return o
	}
	limit := func(L, W float64) (float64, float64) {
		W = max(W, 0.01)
		L = max(L, 0.1)
		if !air && L < W {
			m := (L + W) / 2
			L, W = m, m
		}
		return L, W
	}
	var n normal
	for iter := range 20 {
		n = eval(f.L, f.W, iter > 0)
		det := n.A[0]*n.A[2] - n.A[1]*n.A[1]
		if !(det > 0) {
			return f
		}
		dL := (n.A[2]*n.B[0] - n.A[1]*n.B[1]) / det
		dW := (n.A[0]*n.B[1] - n.A[1]*n.B[0]) / det
		step := 1.0
		for range 8 {
			L, W := limit(f.L+step*dL, f.W+step*dW)
			if m := eval(L, W, iter > 0); m.cost <= n.cost+1e-9 {
				f.L, f.W = L, W
				break
			}
			step /= 2
		}
		if math.Abs(step*dL) < 1e-3*f.L && math.Abs(step*dW) < 1e-3*max(f.W, 0.1) {
			break
		}
	}
	n = eval(f.L, f.W, true)
	det := n.A[0]*n.A[2] - n.A[1]*n.A[1]
	if !(det > 0) {
		return f
	}
	f.cov = [3]float64{n.A[2] / det, -n.A[1] / det, n.A[0] / det}
	if f.n > 2 {
		f.chi2 = n.chi / float64(f.n-2)
		if f.chi2 > 1 {
			for k := range f.cov {
				f.cov[k] *= f.chi2
			}
		}
	}
	f.ok = true
	return f
}
