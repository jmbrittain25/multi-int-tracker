// Package setnet runs the learned multi-look extractors in Go: a small 1D CNN
// that reads each look (its chip and its numbers), and then either attention
// over the set of looks ("learned") or each look alone, summed naively
// ("learned-single", the baseline). They were trained in Python on seed 3
// (scripts/multilook/learned_train.py) and are kept here as net files and as
// ONNX.
package setnet

import (
	_ "embed"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// The nets: "learned" and "learned-single" were taught on dev3 (today's noise,
// about 5 %); "learned-noise" and "learned-single-noise" on n0.1s3, with the
// newer kinds of false alarm (sea, coast, land and rain clutter, discretes,
// wind turbines). docs/fusion/MULTILOOK-LEARNED.md has what each scores.
var (
	//go:embed models/learned.net
	setFile []byte
	//go:embed models/learned-single.net
	singleFile []byte
	//go:embed models/learned-noise.net
	setNoiseFile []byte
	//go:embed models/learned-single-noise.net
	singleNoiseFile []byte
)

// Names are the extractors that the package registers.
var Names = []string{"learned", "learned-single", "learned-noise", "learned-single-noise"}

func init() {
	files := [][]byte{setFile, singleFile, setNoiseFile, singleNoiseFile}
	for i, name := range Names {
		b := files[i]
		multi.Register(name, func() multi.Extractor { return mustLoad(name, b) })
	}
}

var (
	loadMu sync.Mutex
	loaded = map[string]*Extractor{}
)

// mustLoad reads an embedded net once; the extractor is shared, as it keeps
// nothing between calls.
func mustLoad(name string, b []byte) *Extractor {
	loadMu.Lock()
	defer loadMu.Unlock()
	if e, ok := loaded[name]; ok {
		return e
	}
	e, err := New(name, b)
	if err != nil {
		panic(err)
	}
	loaded[name] = e
	return e
}

// Extractor is a learned net as a multi.Extractor. It is safe for use by many
// goroutines: Summarize keeps nothing between calls.
type Extractor struct {
	name     string
	net      *Net
	logPrior []float64
}

// New reads a net file as an extractor of a name.
func New(name string, file []byte) (*Extractor, error) {
	n, err := Read(file)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(n.Classes, multi.Classes()) {
		return nil, fmt.Errorf("setnet: %s was taught other classes", name)
	}
	e := &Extractor{name: name, net: n, logPrior: make([]float64, len(n.Prior))}
	for i, p := range n.Prior {
		e.logPrior[i] = math.Log(max(p, 1e-9))
	}
	return e, nil
}

func (e *Extractor) Name() string { return e.name }

// Net is the net that the extractor runs.
func (e *Extractor) Net() *Net { return e.net }

// Inputs makes the chips and numbers of looks, as the nets read them.
func Inputs(looks []multi.Look) (chips, scal [][]float32) {
	chips, scal = make([][]float32, len(looks)), make([][]float32, len(looks))
	for i := range looks {
		c, ext := Chip(&looks[i])
		chips[i], scal[i] = c, Scalars(&looks[i], ext)
	}
	return chips, scal
}

// Summarize reads a set of looks at what is taken to be one entity.
func (e *Extractor) Summarize(looks []multi.Look) multi.Summary {
	s := multi.Empty(len(looks))
	if len(looks) == 0 {
		return s
	}
	chips, scal := Inputs(looks)
	s = e.summarize(chips, scal)
	s.Span, s.Sides = cover(looks)
	return s
}

// summarize is Summarize from the chips and numbers of the looks.
func (e *Extractor) summarize(chips, scal [][]float32) multi.Summary {
	s := multi.Empty(len(chips))
	o := e.net.Forward(chips, scal)
	s.NoiseProb = make([]float64, len(chips))
	for i, v := range o.Noise {
		s.NoiseProb[i] = sigmoid(float64(v))
	}
	s.ClassLL = make([]float64, len(e.logPrior))
	var ml, vl, mw, vw float64
	if e.net.Kind == "single" {
		// Each look alone, summed as if they were independent, each weighed by
		// the chance that it is no false alarm.
		var pl, pw, sl, sw float64
		for i := range o.Looks {
			w := 1 - s.NoiseProb[i]
			ll := logSoftmax(o.Looks[i])
			for c := range s.ClassLL {
				s.ClassLL[c] += w * (ll[c] - e.logPrior[c])
			}
			r := o.LReg[i]
			a, b := w*math.Exp(-clampLV(r[1])), w*math.Exp(-clampLV(r[3]))
			pl, sl, pw, sw = pl+a, sl+a*float64(r[0]), pw+b, sw+b*float64(r[2])
		}
		if pl <= 0 || pw <= 0 {
			return s
		}
		ml, vl, mw, vw = sl/pl, 1/pl, sw/pw, 1/pw
	} else {
		ll := logSoftmax(o.Logits)
		for c := range s.ClassLL {
			s.ClassLL[c] = ll[c] - e.logPrior[c]
		}
		s.Embedding = o.Embed
		ml, vl, mw, vw = float64(o.Reg[0]), math.Exp(clampLV(o.Reg[1])), float64(o.Reg[2]), math.Exp(clampLV(o.Reg[3]))
	}
	// Log normal: the median, and the sigma of the log times it.
	s.Length, s.LengthSigma = math.Exp(ml), math.Exp(ml)*math.Sqrt(vl)
	s.Width, s.WidthSigma = math.Exp(mw), math.Exp(mw)*math.Sqrt(vw)
	s.Extra = map[string]float64{"log_length": ml, "log_length_var": vl, "log_width": mw, "log_width_var": vw}
	return s
}

// Same is the log likelihood ratio that two summaries are of one entity: a
// logistic fit on pairs of seed 3 of the similarity of the embeddings, the
// agreement of class and the differences of length and width.
func (e *Extractor) Same(a, b *multi.Summary) float64 {
	f := e.net.Same
	if len(f.W) == 0 {
		return 0
	}
	v := f.Bias - f.PriorLogOdds
	for i, name := range f.Features {
		v += f.W[i] * e.feature(name, a, b)
	}
	return v
}

// feature is one number of a pair of summaries, as the fit of Same reads it;
// learned_export.py computes the same.
func (e *Extractor) feature(name string, a, b *multi.Summary) float64 {
	switch name {
	case "cos":
		if len(a.Embedding) != len(b.Embedding) || len(a.Embedding) == 0 {
			return 0
		}
		var s float64
		for i, x := range a.Embedding {
			s += float64(x) * float64(b.Embedding[i])
		}
		return s
	case "class":
		if len(a.ClassLL) != len(e.logPrior) || len(b.ClassLL) != len(e.logPrior) {
			return 0
		}
		ab, aa, bb := make([]float64, len(e.logPrior)), make([]float64, len(e.logPrior)), make([]float64, len(e.logPrior))
		for c, p := range e.logPrior {
			ab[c], aa[c], bb[c] = a.ClassLL[c]+b.ClassLL[c]+p, a.ClassLL[c]+p, b.ClassLL[c]+p
		}
		return logSumExp(ab) - logSumExp(aa) - logSumExp(bb)
	case "dlen", "dwid":
		k := "log_length"
		if name == "dwid" {
			k = "log_width"
		}
		ma, okA := a.Extra[k]
		mb, okB := b.Extra[k]
		if !okA || !okB {
			return 0
		}
		d := ma - mb
		return d * d / (a.Extra[k+"_var"] + b.Extra[k+"_var"])
	}
	return 0
}

// cover is the span of folded aspect of looks, and how many sides 10 degrees
// apart they see.
func cover(looks []multi.Look) (span float64, sides int) {
	lo, hi := math.Inf(1), math.Inf(-1)
	seen := map[int]bool{}
	for i := range looks {
		a := looks[i].Folded()
		if math.IsNaN(a) {
			continue
		}
		lo, hi = min(lo, a), max(hi, a)
		seen[int(a/10)] = true
	}
	if len(seen) == 0 {
		return math.NaN(), 0
	}
	return hi - lo, len(seen)
}

func clampLV(v float32) float64 { return min(max(float64(v), -8), 6) }

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func logSoftmax(x []float32) []float64 {
	o := make([]float64, len(x))
	for i, v := range x {
		o[i] = float64(v)
	}
	z := logSumExp(o)
	for i := range o {
		o[i] -= z
	}
	return o
}

func logSumExp(x []float64) float64 {
	m := math.Inf(-1)
	for _, v := range x {
		m = max(m, v)
	}
	if math.IsInf(m, -1) {
		return m
	}
	var s float64
	for _, v := range x {
		s += math.Exp(v - m)
	}
	return m + math.Log(s)
}
