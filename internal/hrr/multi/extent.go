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
	widthDoubt = 0.6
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

// aspectVar is the variance of the extent that the doubt of a look's aspect gives.
func (f *fit) aspectVar(l *Look) float64 {
	sa := math.Hypot(min(l.AspectSigma, 90), aspectLeast)
	if math.IsNaN(sa) {
		sa = 90
	}
	e0 := f.predict(l)
	xs := [5]float64{-2.857, -1.356, 0, 1.356, 2.857}
	ws := [5]float64{0.0113, 0.2221, 0.5333, 0.2221, 0.0113}
	v := 0.0
	m := *l
	for k, x := range xs {
		m.Aspect = l.Aspect + x*sa
		v += ws[k] * sq(f.predict(&m)-e0)
	}
	return v
}

// FitExtent fits length and width to the extents of looks, robustly (Huber),
// with each look's doubt of aspect. Length is at least the width on the ground
// and at sea; aircraft may be wider than long. prior weighs down looks, 1 for all.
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
	// Start from the inverse-variance mean of lengths of single looks.
	var lens, sds []float64
	for _, i := range idx {
		l, s := OneLength(&looks[i], &ts[i])
		lens, sds = append(lens, l), append(sds, s)
	}
	L0, _ := Combined(lens, sds)
	if math.IsNaN(L0) {
		L0 = ts[idx[0]].Extent
	}
	// Extents are all small for small things; keep the prior from naming nothing.
	L0 = max(L0, 1)
	f.L, f.W = L0, widthShare[f.dom]*L0
	rho := widthShare[f.dom]
	air := f.dom == 2
	f.weight = make([]float64, len(looks))
	for iter := range 8 {
		// Normal equations with a loose prior of W near rho·L and of L near L0.
		var A [3]float64 // aa, ab, bb
		var B [2]float64
		tau := widthDoubt * max(f.L, L0*0.5, 1)
		pw := 1 / sq(tau)
		A[0] += pw * rho * rho
		A[1] += -pw * rho
		A[2] += pw
		lw := 1 / sq(3*L0)
		A[0] += lw
		B[0] += lw * L0
		chi, dof := 0.0, 0.0
		for _, i := range idx {
			l, t := &looks[i], &ts[i]
			a, b := f.coeffs(l)
			v := sq(t.ExtentSigma) + f.aspectVar(l) + sq(modelShare*max(t.Extent, f.predict(l)))
			w := 1.0
			if iter > 0 {
				u := (t.Extent - f.predict(l)) / math.Sqrt(v)
				if math.Abs(u) > huberK {
					w = huberK / math.Abs(u)
				}
				chi += w * u * u
				dof++
			}
			if keep != nil {
				w *= keep[i]
			}
			f.weight[i] = w
			w /= v
			A[0] += w * a * a
			A[1] += w * a * b
			A[2] += w * b * b
			B[0] += w * a * t.Extent
			B[1] += w * b * t.Extent
		}
		det := A[0]*A[2] - A[1]*A[1]
		if !(det > 0) {
			return f
		}
		L := (A[2]*B[0] - A[1]*B[1]) / det
		W := (A[0]*B[1] - A[1]*B[0]) / det
		// Keep to L ≥ W ≥ 0 (W ≥ 0 only, for aircraft).
		if W < 0 {
			W = 0
			L = B[0] / A[0]
		}
		if !air && L < W {
			// Along the line L = W.
			s := A[0] + 2*A[1] + A[2]
			L = (B[0] + B[1]) / s
			W = L
		}
		L = max(L, 0)
		f.L, f.W = L, W
		f.cov = [3]float64{A[2] / det, -A[1] / det, A[0] / det}
		if dof > 2 {
			f.chi2 = chi / (dof - 2)
		}
	}
	if f.chi2 > 1 {
		for k := range f.cov {
			f.cov[k] *= f.chi2
		}
	}
	f.ok = true
	return f
}
