package multi

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
)

// floorCos keeps one look near broadside from claiming a length: there the
// extent is mostly width, and the length it gives is at most ten times it.
const floorCos = 0.1

// aspectLeast is one sigma of the aspect even when the course is sure: the
// target does not point exactly where it goes.
const aspectLeast = 2.0

// OneLength is the length that one look gives alone: its extent over the share
// of the length that lies on the line of sight, as if the width were nothing.
// Errors are as shares: logSigma is one sigma of the logarithm, honest about the
// extent, the width, the aspect and the course.
func OneLength(l *Look, t *Target) (length, logSigma float64) { return oneLength(l, t, -1) }

// oneLength is OneLength, or if dom is a domain (0 ground, 1 maritime, 2 air),
// with the width and height taken as the shares of the length typical of it.
func oneLength(l *Look, t *Target, dom int) (length, logSigma float64) {
	if !t.OK || math.IsNaN(l.Aspect) {
		return math.NaN(), math.NaN()
	}
	ce := math.Cos(clamp(l.Grazing, 0, 89) * math.Pi / 180)
	se := math.Sin(clamp(l.Grazing, 0, 89) * math.Pi / 180)
	rho, eta := 0.0, 0.0
	if dom >= 0 && dom < 3 {
		rho, eta = widthShare[dom], heightShare[dom]
	}
	den := func(a float64) float64 {
		s, c := math.Sincos(a * math.Pi / 180)
		return max((math.Abs(c)+rho*math.Abs(s))*ce+eta*se, floorCos)
	}
	e := t.Extent
	length = e / den(l.Aspect)
	sa := math.Hypot(min(l.AspectSigma, 90), aspectLeast)
	if math.IsNaN(sa) {
		sa = 90
	}
	// The spread of log den over the doubt of the aspect, by Gauss-Hermite.
	va := 0.0
	for k, x := range ghX {
		va += ghW[k] * sq(math.Log(den(l.Aspect+x*sa)/den(l.Aspect)))
	}
	// What the width and height add to the extent, taken as a share of the length.
	sin := math.Abs(math.Sin(l.Aspect * math.Pi / 180))
	wh := (0.25*sin*ce + 0.2*se) / den(l.Aspect)
	if dom >= 0 {
		// Then only the doubt of the shares is left.
		wh = (widthDoubt*rho*sin*ce + 0.5*eta*se) / den(l.Aspect)
	}
	floor := t.Floor / max(e, t.Floor)
	return length, math.Sqrt(sq(t.LogSigma) + sq(floor) + va + sq(math.Log1p(wh)))
}

// Nodes and weights of Gauss-Hermite for a normal of unit sigma.
var (
	ghX = [5]float64{-2.857, -1.356, 0, 1.356, 2.857}
	ghW = [5]float64{0.0113, 0.2221, 0.5333, 0.2221, 0.0113}
)

// Combined is the mean of lengths weighted by the inverse variance of their
// logarithms, and one sigma of it in metres. Means of logarithms do not favour
// the looks that saw least, as a mean of metres with sigmas in shares would.
func Combined(v, logSD []float64) (mean, sigma float64) {
	var w, m float64
	for i := range v {
		if math.IsNaN(v[i]) || !(v[i] > 0) || !(logSD[i] > 0) {
			continue
		}
		k := 1 / sq(logSD[i])
		w += k
		m += k * math.Log(v[i])
	}
	if w == 0 {
		return math.NaN(), math.NaN()
	}
	mean = math.Exp(m / w)
	return mean, mean / math.Sqrt(w)
}

// sizeModel is how far from its class a member, and an estimate, may be.
type sizeModel struct {
	Member  float64 // share: members of a class differ by about this
	Model   float64 // share: what estimates get wrong that their sigma does not say
	Outlier float64 // chance that an estimate is of no use
}

var sizes = sizeModel{Member: 0.03, Model: 0.08, Outlier: 0.03}

// sizeLL is the log likelihood of an estimated size, for a class of size want.
// Sizes are compared as logarithms: their errors are more alike as shares.
func sizeLL(got, sd, want float64) float64 {
	if math.IsNaN(got) || math.IsNaN(sd) || want <= 0 {
		return 0
	}
	g := max(got, 0.3)
	s := math.Sqrt(sq(sd/max(g, 1)) + sq(sizes.Member) + sq(sizes.Model))
	z := (math.Log(g) - math.Log(want)) / s
	// A wide floor: a useless estimate is spread over a factor of 100.
	return math.Log((1-sizes.Outlier)*math.Exp(-z*z/2)/(s*math.Sqrt(2*math.Pi)) + sizes.Outlier/math.Log(100))
}

// SizeLL is the log likelihood of a length and a width (either may be NaN) for every class.
func SizeLL(length, lsd, width, wsd float64) []float64 {
	o := make([]float64, len(class.All))
	for c, k := range class.All {
		o[c] = sizeLL(length, lsd, k.Length) + sizeLL(width, wsd, k.Width)
	}
	return o
}

// Single reads every look alone and then combines what they say: the baseline
// that reading looks together must beat. With Shares, each look takes the width
// and height as the shares of the length typical of its domain, as the fit of
// many looks does when they do not tell.
type Single struct{ Shares bool }

func (x Single) Name() string {
	if x.Shares {
		return "single_shares"
	}
	return "single"
}

func (x Single) Summarize(looks []Look) Summary {
	s := Empty(len(looks))
	s.Extra = map[string]float64{}
	n := len(looks)
	lens, sds := make([]float64, n), make([]float64, n)
	ts := make([]Target, n)
	noise := model("noise_"+x.Name(), "noise_single")
	s.NoiseProb = make([]float64, n)
	var real []Look
	var rt []Target
	for i := range looks {
		ts[i] = Prepare(&looks[i])
		s.NoiseProb[i] = noise.prob(aloneFeatures(&looks[i], &ts[i]))
		// A look that looks like noise by itself is left out, as a gate of the
		// hot path would.
		if s.NoiseProb[i] >= 0.5 {
			lens[i], sds[i] = math.NaN(), math.NaN()
			continue
		}
		real, rt = append(real, looks[i]), append(rt, ts[i])
		dom := -1
		if x.Shares {
			dom = max(0, domainOf(looks))
		}
		lens[i], sds[i] = oneLength(&looks[i], &ts[i], dom)
	}
	s.Span, s.Sides = spanSides(looks)
	s.Length, s.LengthSigma = Combined(lens, sds)
	s.ClassLL = SizeLL(s.Length, s.LengthSigma, math.NaN(), math.NaN())
	addLL(s.ClassLL, rcsClassLL(real, rt))
	s.Width, s.WidthSigma = widthOfClass(s.ClassLL, looks)
	s.Embedding = []float32{float32(s.Length), float32(s.LengthSigma), float32(s.Width), float32(s.WidthSigma)}
	s.Embedding = append(s.Embedding, classEmbed(s.ClassLL, looks)...)
	return s
}

func (x Single) Same(a, b *Summary) float64 {
	return model("same_"+x.Name(), "same_single").llr(singlePair(a, b))
}

func (Single) LookFeatures(looks []Look, s *Summary) [][]float64 {
	o := make([][]float64, len(looks))
	for i := range looks {
		t := Prepare(&looks[i])
		o[i] = aloneFeatures(&looks[i], &t)
	}
	return o
}

func (Single) PairFeatures(a, b *Summary) []float64 { return singlePair(a, b) }

// singlePair compares lengths and classes.
func singlePair(a, b *Summary) []float64 {
	if len(a.Embedding) < 4 || len(b.Embedding) < 4 {
		return []float64{0, 0, 0}
	}
	return []float64{sizeAgree(a.Length, a.LengthSigma, b.Length, b.LengthSigma), classOverlap(a.Embedding[4:], b.Embedding[4:]), 1}
}

// sizeAgree is minus half the square of how many sigmas two sizes lie apart, as shares.
func sizeAgree(a, sa, b, sb float64) float64 {
	if math.IsNaN(a) || math.IsNaN(b) {
		return 0
	}
	a, b = max(a, 0.3), max(b, 0.3)
	s := math.Hypot(sa/a, sb/b)
	s = math.Hypot(s, sizes.Member)
	z := (math.Log(a) - math.Log(b)) / s
	return -min(z*z, 50) / 2
}

// widthOfClass is the width that the classes give, weighted by what the looks say of them.
func widthOfClass(ll []float64, looks []Look) (float64, float64) {
	p := classPost(ll, looks)
	var m, m2 float64
	for c, k := range class.All {
		m += p[c] * k.Width
		m2 += p[c] * k.Width * k.Width
	}
	return m, math.Sqrt(max(m2-m*m, 0) + sq(0.1*m))
}

// classPost is the posterior of the classes of the domain the looks were searched
// in, with the same prior for each.
func classPost(ll []float64, looks []Look) []float64 {
	dom := domainOf(looks)
	p := make([]float64, len(ll))
	top := math.Inf(-1)
	for c, v := range ll {
		if inDomain(c, dom) {
			top = max(top, v)
		}
	}
	sum := 0.0
	for c, v := range ll {
		if inDomain(c, dom) {
			p[c] = math.Exp(v - top)
			sum += p[c]
		}
	}
	for c := range p {
		p[c] /= max(sum, 1e-300)
	}
	return p
}

// classEmbed is the posterior as float32, for comparing two sets.
func classEmbed(ll []float64, looks []Look) []float32 {
	p := classPost(ll, looks)
	o := make([]float32, len(p))
	for i, v := range p {
		o[i] = float32(v)
	}
	return o
}

// classOverlap is the log of the chance that two posteriors name the same class,
// over that of two picked alike at random from the domain.
func classOverlap(a, b []float32) float64 {
	n := min(len(a), len(b), len(class.All))
	var s, sa, sb float64
	k := 0
	for c := range n {
		s += float64(a[c]) * float64(b[c])
		if a[c] > 0 || b[c] > 0 {
			k++
		}
		sa += float64(a[c])
		sb += float64(b[c])
	}
	if sa == 0 || sb == 0 || k == 0 {
		return 0
	}
	return math.Log(max(s/(sa*sb), 1e-6) * float64(k))
}

func domainOf(looks []Look) int {
	var n [3]int
	for i := range looks {
		switch looks[i].Mode {
		case "ground":
			n[0]++
		case "maritime":
			n[1]++
		case "air":
			n[2]++
		}
	}
	best := -1
	for d := range n {
		if n[d] > 0 && (best < 0 || n[d] > n[best]) {
			best = d
		}
	}
	return best
}

// inDomain says whether class c is found in domain d (0 ground, 1 maritime, 2 air).
func inDomain(c, d int) bool {
	if d < 0 || d > 2 {
		return true
	}
	k := int(class.All[c].Kind) - 1
	a := int(class.All[c].Also) - 1
	return k == d || a == d
}

func addLL(a, b []float64) {
	for i := range a {
		if i < len(b) {
			a[i] += b[i]
		}
	}
}

// spanSides is the folded aspect that looks cover, and the sides 10 degrees apart.
func spanSides(looks []Look) (float64, int) {
	lo, hi := math.Inf(1), math.Inf(-1)
	seen := map[int]bool{}
	for i := range looks {
		if math.IsNaN(looks[i].Aspect) {
			continue
		}
		f := looks[i].Folded()
		lo, hi = min(lo, f), max(hi, f)
		seen[int(f/10)] = true
	}
	if len(seen) == 0 {
		return math.NaN(), 0
	}
	return hi - lo, len(seen)
}
