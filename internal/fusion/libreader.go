package fusion

import (
	"math"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// The library, read as the fusion reads the looks of a piece without a reader of
// many looks: each look through the library alone, the evidence added with the
// discounts of Piece.weigh. It is the baseline that readers of many looks are
// measured against, under the name "library".
func init() {
	multi.Register("library", func() multi.Extractor {
		return &LibraryReader{Label: "library", Libs: DefaultLibraries(), Tune: DefaultTune}
	})
	// The simulator's own model of reflections, as an upper bound: what a library
	// learned from labelled looks of this simulator, as the learned nets are, can do.
	multi.Register("library-simulator", func() multi.Extractor {
		l, _ := Named("simulator")
		return &LibraryReader{Label: "library-simulator", Libs: l, Tune: DefaultTune}
	})
}

// LibraryReader is a multi.Extractor that uses nothing but the library.
type LibraryReader struct {
	Label string // the name it is registered under
	Libs  Libraries
	Tune  Tune
}

func (r *LibraryReader) Name() string { return r.Label }

// detection rebuilds what Prepare reads of a detection from a look, with the
// course such that the aspect is the look's.
func detection(l *multi.Look) *feed.Detection {
	d := &feed.Detection{RCS: l.RCS, RCSSigma: l.RCSSigma, Grazing: l.Grazing, LookBearing: l.Aspect}
	d.Collected = time.UnixMilli(int64(l.T * 1000))
	d.HRR = feed.HRR{Bandwidth: l.Bandwidth, Resolution: l.Resolution, BinSpacing: l.Bin, RefBin: l.RefBin, Noise: 10 * math.Log10(l.Noise)}
	d.HRR.Profile = make([]float32, len(l.Power))
	for i, v := range l.Power {
		d.HRR.Profile[i] = float32(10 * math.Log10(max(v, 1e-30)))
	}
	return d
}

// Evidence adds up the looks as Piece.weigh does: by side, a few looks for each,
// discounted for how alike looks of one side and of different sides are.
func (r *LibraryReader) Evidence(looks []multi.Look) Evidence {
	tu := r.Tune
	type side struct{ hits []int }
	sides := map[int]*side{}
	prepared := make([]Look, len(looks))
	for i := range looks {
		prepared[i] = Prepare(detection(&looks[i]), 0, looks[i].AspectSigma*geo.Deg)
		b := int(prepared[i].Az/tu.SideDeg) + 1000*int(prepared[i].El/15)
		s := sides[b]
		if s == nil {
			s = &side{}
			sides[b] = s
		}
		s.hits = append(s.hits, i)
	}
	e := NewEvidence()
	for _, b := range keys(sides) {
		s := sides[b]
		use := s.hits
		if n := len(use); n > looksPerSide {
			use = []int{s.hits[0], s.hits[n/2], s.hits[n-1]}
		}
		w := effective(float64(len(s.hits)), tu.Repeat) / float64(len(use))
		for _, i := range use {
			e.Add(r.Libs.For(looks[i].Bandwidth).Evidence(&prepared[i], tu.HRRTrust), w)
		}
	}
	if n := float64(len(sides)); n > 0 {
		scale := effective(n, tu.Across) / n
		for i := range e {
			e[i] *= scale
		}
	}
	return e
}

// Summarize gives the class and size that the library makes of the looks.
func (r *LibraryReader) Summarize(looks []multi.Look) multi.Summary {
	s := multi.Empty(len(looks))
	if len(looks) == 0 {
		return s
	}
	e := r.Evidence(looks)
	n := len(scales)
	s.ClassLL = make([]float64, len(Classes)-1) // Other is not one of multi.Classes
	post := make([]float64, len(e))
	top := math.Inf(-1)
	for i := range e {
		post[i] = e[i] + logPrior[i]
		top = max(top, post[i])
	}
	var sum, mL, mL2, mW, mW2 float64
	for i := range post {
		post[i] = math.Exp(post[i] - top)
		sum += post[i]
	}
	for c := range s.ClassLL {
		num, den := math.Inf(-1), math.Inf(-1)
		for j := range n {
			k := c*n + j
			num = addLog(num, e[k]+logPrior[k])
			den = addLog(den, logPrior[k])
		}
		s.ClassLL[c] = num - den
	}
	for i, p := range post {
		p /= sum
		mL += p * Cells[i].Length
		mL2 += p * Cells[i].Length * Cells[i].Length
		mW += p * Cells[i].Width
		mW2 += p * Cells[i].Width * Cells[i].Width
	}
	s.Length, s.LengthSigma = mL, math.Sqrt(max(mL2-mL*mL, 0))
	s.Width, s.WidthSigma = mW, math.Sqrt(max(mW2-mW*mW, 0))
	fold := func(l *multi.Look) float64 { return l.Folded() }
	lo, hi := 180.0, 0.0
	seen := map[int]bool{}
	for i := range looks {
		a := fold(&looks[i])
		lo, hi = min(lo, a), max(hi, a)
		seen[int(a/10)] = true
	}
	s.Span, s.Sides = hi-lo, len(seen)
	return s
}

// Same is how much better one class explains both summaries than two, with
// every class as likely as the next: the library knows classes, not individuals.
func (r *LibraryReader) Same(a, b *multi.Summary) float64 {
	if len(a.ClassLL) == 0 || len(b.ClassLL) == 0 {
		return 0
	}
	j, x, y := math.Inf(-1), math.Inf(-1), math.Inf(-1)
	for c := range a.ClassLL {
		j = addLog(j, a.ClassLL[c]+b.ClassLL[c])
		x = addLog(x, a.ClassLL[c])
		y = addLog(y, b.ClassLL[c])
	}
	return clamp(j-x-y+math.Log(float64(len(a.ClassLL))), -maxFeature, maxFeature)
}
