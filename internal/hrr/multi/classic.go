package multi

import "math"

// Classic reads a set of looks together, without learning beyond a few
// calibrated weights: a fit of length and width to the extents from all sides,
// an image from range-only tomography, the layout of strong parts along the
// body, and RCS kept by geometry.
type Classic struct{}

func init() {
	Register("classic", func() Extractor { return Classic{} })
	Register("single", func() Extractor { return Single{} })
	Register("single_shares", func() Extractor { return Single{Shares: true} })
}

func (Classic) Name() string { return "classic" }

// The embedding starts with a header of embHead numbers.
const embHead = 11

// read is all that Classic finds in a set, before it is put into a Summary.
type read struct {
	ts    []Target
	f     fit
	img   image
	lay   []float64
	nLay  int
	keep  []float64 // weight of each look: 1 less its chance of being noise
	prof  [][]float64
	noise []float64
	feats [][]float64
}

func (Classic) read(looks []Look) read {
	n := len(looks)
	r := read{ts: make([]Target, n), keep: make([]float64, n), noise: make([]float64, n)}
	alone := make([][]float64, n)
	// First what each look says alone, as a gate would: the rest that each look
	// is judged against are the looks that pass it. When noise outnumbers the
	// target ten to one, the rest would otherwise be mostly noise.
	gate := model("noise_single", "")
	real := make([]bool, n)
	for i := range looks {
		r.ts[i] = Prepare(&looks[i])
		alone[i] = aloneFeatures(&looks[i], &r.ts[i])
		r.keep[i] = 1 - gate.prob(alone[i])
		real[i] = r.keep[i] >= 0.5
		if !real[i] {
			r.keep[i] = 0
		}
	}
	r.f = fitExtent(looks, r.ts, r.keep)
	r.prof = profiles(looks, r.ts)
	// Judge each look against the rest, then fit again without what looks like noise.
	m := model("noise_classic", "")
	r.feats = make([][]float64, n)
	for i := range looks {
		var tg []float64
		if n > 1 {
			tg = together(looks, r.ts, i, &r.f, r.prof, real)
		} else {
			tg = []float64{0, 0, 0, 0, 0, 0}
		}
		r.feats[i] = append(append([]float64(nil), alone[i]...), tg...)
		r.noise[i] = m.prob(r.feats[i])
		// What looks more like noise than not is left out, as by the gate;
		// the rest weigh by how real they look.
		r.keep[i] = 1 - r.noise[i]
		if r.noise[i] >= 0.5 {
			r.keep[i] = 0
		}
	}
	if n > 1 {
		r.f = fitExtent(looks, r.ts, r.keep)
	}
	L := r.f.L
	if !r.f.ok {
		var lens, sds []float64
		for i := range looks {
			l, s := OneLength(&looks[i], &r.ts[i])
			lens, sds = append(lens, l), append(sds, s)
		}
		L, _ = Combined(lens, sds)
	}
	if L > 0 {
		r.img = tomogram(looks, r.ts, L, r.keep)
		r.lay, r.nLay = layout(looks, r.ts, L, r.keep)
	}
	return r
}

func (c Classic) Summarize(looks []Look) Summary {
	s := Empty(len(looks))
	s.Extra = map[string]float64{}
	if len(looks) == 0 {
		return s
	}
	r := c.read(looks)
	s.Span, s.Sides = spanSides(looks)
	if r.f.ok {
		s.Length, s.LengthSigma = r.f.L, math.Sqrt(r.f.cov[0])
		s.Width, s.WidthSigma = r.f.W, math.Sqrt(r.f.cov[2])
		s.Extra["fit_chi2"] = r.f.chi2
		s.Extra["fit_looks"] = float64(r.f.n)
	}
	s.Extra["tomo_coverage"] = r.img.coverage
	if r.img.ok {
		s.Extra["tomo_length"] = r.img.length
		s.Extra["tomo_width"] = r.img.width
		s.Extra["tomo_scatterers"] = float64(len(r.img.scatters))
		s.Extra["tomo_narrow"] = 0
	} else {
		s.Extra["tomo_narrow"] = 1
	}
	s.Extra["layout_looks"] = float64(r.nLay)
	s.ClassLL = SizeLL(s.Length, s.LengthSigma, s.Width, s.WidthSigma)
	// RCS of looks that look like noise says nothing of the class.
	var real []Look
	var rt []Target
	for i := range looks {
		if r.keep[i] >= 0.5 {
			real, rt = append(real, looks[i]), append(rt, r.ts[i])
		}
	}
	addLL(s.ClassLL, rcsClassLL(real, rt))
	s.NoiseProb = r.noise
	// The width that is reported is the one measured, joined with the width of
	// the classes that the set is like: few looks see the beam of a ship well.
	if r.f.ok {
		s.Extra["fit_width"], s.Extra["fit_width_sigma"] = s.Width, s.WidthSigma
		cw, csd := widthOfClass(s.ClassLL, looks)
		a, b := 1/sq(max(s.WidthSigma, 0.05)), 1/sq(max(csd, 0.05))
		s.Width, s.WidthSigma = (a*s.Width+b*cw)/(a+b), 1/math.Sqrt(a+b)
	}

	img := r.img.embed(s.Length, s.Width)
	rcs := geoRCS(real, rt)
	post := classEmbed(s.ClassLL, looks)
	match := matchEntries(looks, r.ts, r.keep)
	e := []float32{float32(s.Length), float32(s.LengthSigma), float32(s.Width), float32(s.WidthSigma),
		float32(len(r.lay)), float32(len(img)), float32(len(rcs)), float32(len(post)), float32(len(looks)), float32(r.nLay),
		float32(len(match))}
	for _, v := range r.lay {
		e = append(e, float32(v))
	}
	e = append(e, img...)
	e = append(e, rcs...)
	e = append(e, post...)
	e = append(e, match...)
	s.Embedding = e
	return s
}

// parts cuts an embedding of Classic into its pieces.
type parts struct {
	n, nLay float64
	lay     []float32
	img     []float32
	rcs     []float32
	post    []float32
	match   []float32
}

func cut(e []float32) (parts, bool) {
	var p parts
	if len(e) < embHead {
		return p, false
	}
	nl, ni, nr, nc, nm := int(e[4]), int(e[5]), int(e[6]), int(e[7]), int(e[10])
	if len(e) != embHead+nl+ni+nr+nc+nm {
		return p, false
	}
	at := embHead
	p.lay = e[at : at+nl]
	at += nl
	p.img = e[at : at+ni]
	at += ni
	p.rcs = e[at : at+nr]
	at += nr
	p.post = e[at : at+nc]
	at += nc
	p.match = e[at : at+nm]
	p.n, p.nLay = float64(e[8]), float64(e[9])
	return p, true
}

// classicNames name PairFeatures of Classic.
var classicNames = []string{"length_agree", "width_agree", "layout_corr", "has_layout", "image_corr", "has_image", "rcs_llr", "rcs_shared", "class_overlap", "log_n", "layout_looks", "match_corr", "has_match", "log_matches"}

func (Classic) PairFeatures(a, b *Summary) []float64 {
	pa, oka := cut(a.Embedding)
	pb, okb := cut(b.Embedding)
	if !oka || !okb {
		return make([]float64, len(classicNames))
	}
	o := make([]float64, len(classicNames))
	o[0] = sizeAgree(a.Length, a.LengthSigma, b.Length, b.LengthSigma)
	o[1] = sizeAgree(a.Width, a.WidthSigma, b.Width, b.WidthSigma)
	if len(pa.lay) == layoutBins && len(pb.lay) == layoutBins {
		x, y := make([]float64, layoutBins), make([]float64, layoutBins)
		for j := range x {
			x[j], y[j] = float64(pa.lay[j]), float64(pb.lay[j])
		}
		if c := corrShift(x, y, 2); c > -1 {
			o[2], o[3] = c, 1
		}
	}
	if c := imageCorr(pa.img, pb.img); !math.IsNaN(c) {
		o[4], o[5] = c, 1
	}
	llr, shared := rcsSame(pa.rcs, pb.rcs)
	o[6], o[7] = llr, math.Log1p(float64(shared))
	o[8] = classOverlap(pa.post, pb.post)
	o[9] = math.Log(max(1, min(pa.n, pb.n)))
	o[10] = math.Log1p(min(pa.nLay, pb.nLay))
	long := (a.Length+b.Length)/2 > matchLongAt
	if c, n := matchSame(pa.match, pb.match, long); n > 0 {
		o[11], o[12], o[13] = c, 1, math.Log1p(float64(n))
	}
	return o
}

func (c Classic) Same(a, b *Summary) float64 {
	return model("same_classic", "").llr(c.PairFeatures(a, b))
}

func (c Classic) LookFeatures(looks []Look, s *Summary) [][]float64 {
	return c.read(looks).feats
}

// profiles are the looks on a common line of cells along the line of sight, on
// the ground, for comparing one with another.
func profiles(looks []Look, ts []Target) [][]float64 {
	R := 0.0
	for i := range looks {
		if ts[i].OK {
			R = max(R, ts[i].Extent/math.Cos(clamp(looks[i].Grazing, 0, 80)*math.Pi/180)+2*looks[i].Resolution)
		}
	}
	if R <= 0 {
		return nil
	}
	const m = 32
	h := 1.5 * R / m
	o := make([][]float64, len(looks))
	for i := range looks {
		if ts[i].OK {
			o[i] = onGrid(&looks[i], &ts[i], ts[i].Centroid, h, m)
		}
	}
	return o
}
