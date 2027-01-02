package hotstate

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/nn"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Learned compares what the small network of internal/hrr/nn says of a look
// with what it said of the track's looks before: the embedding of the look
// against the mean direction of the track's embeddings (their cosine), and the
// class probabilities of the look against the mean of the track's, over the
// mean of anything in the search mode. The two go into one log likelihood
// ratio, a·cosine + b·log(Σ q·p/π) + c, with a, b and c for each search mode
// fitted on the base run (a logistic regression of the looks of each entity
// against its own earlier looks and against looks of other entities within 5
// km and 10 minutes, with even weights, so that it is a ratio and not a
// posterior). The network runs once for each detection, whatever the number of
// tracks it is compared with.
//
// The network reads the RCS of a look beside its profile, so RCS that wanders
// moves the embedding too.
type Learned struct {
	Model       *nn.Model
	Fit         [4][3]float64 // a, b, c by search mode
	Least, Most float64
	pop         [4][]float64 // mean class probabilities of the looks taken
	popN        [4]float64

	mu   sync.Mutex
	last *feed.Detection
	out  nn.Output
	ok   bool
}

// NewLearned loads the built-in network.
func NewLearned() (*Learned, error) {
	m := nn.Default()
	if m == nil {
		return nil, fmt.Errorf("hotstate: no network in internal/hrr/models")
	}
	l := &Learned{Model: m, Least: -12, Most: 6, Fit: [4][3]float64{
		{3.133, 0.887, -3.323}, // unknown: as ground
		{3.133, 0.887, -3.323},
		{24.928, 0.670, -24.870},
		{16.828, 0.331, -15.118},
	}}
	for k := range l.pop {
		l.pop[k] = make([]float64, len(m.Classes))
	}
	return l, nil
}

// run gives the network's output for a detection, once.
func (l *Learned) run(d *feed.Detection) (nn.Output, bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if d == l.last {
		return l.out, l.ok
	}
	l.last, l.ok = d, false
	h := hrr.Prepare(d, math.NaN(), d.Grazing)
	if !h.Empty() {
		l.Model.RunInto(hrr.Chip(&h), hrr.Side(&h), &l.out)
		l.ok = true
	}
	o := l.out
	o.Embedding = append([]float32(nil), l.out.Embedding...)
	o.Classes = append([]float32(nil), l.out.Classes...)
	return o, l.ok
}

func (l *Learned) prior(k wire.Kind, c int) float64 {
	const n0 = 20
	return (l.pop[k][c] + n0/float64(len(l.pop[k]))) / (l.popN[k] + n0)
}

func (l *Learned) New() feedtracker.FeatureState { return &learnedState{l: l} }

type learnedState struct {
	l    *Learned
	sum  []float64 // of the embeddings
	cls  []float64 // mean class probabilities
	n    int
	kind wire.Kind
}

func (s *learnedState) score(k wire.Kind, cos, cl float64) float64 {
	f := &s.l.Fit[k]
	return clamp(f[0]*cos+f[1]*cl+f[2], s.l.Least, s.l.Most)
}

// against gives the cosine and the class term of an embedding and class
// probabilities against the state.
func (s *learnedState) against(k wire.Kind, e []float32, p []float32) (cos, cl float64) {
	var dot, norm float64
	for i, v := range s.sum {
		dot += v * float64(e[i])
		norm += v * v
	}
	if norm > 0 {
		cos = dot / math.Sqrt(norm)
	}
	x := 0.0
	for c, q := range s.cls {
		x += q * float64(p[c]) / s.l.prior(k, c)
	}
	return cos, math.Log(math.Max(x, 1e-4))
}

func (s *learnedState) Compare(d *feed.Detection, course, sigma float64) float64 {
	if s.n == 0 {
		return 0
	}
	o, ok := s.l.run(d)
	if !ok {
		return 0
	}
	k := wire.ParseKind(d.Mode)
	cos, cl := s.against(k, o.Embedding, o.Classes)
	return s.score(k, cos, cl)
}

func (s *learnedState) Take(d *feed.Detection, course, sigma float64) {
	o, ok := s.l.run(d)
	if !ok {
		return
	}
	s.kind = wire.ParseKind(d.Mode)
	if s.sum == nil {
		s.sum, s.cls = make([]float64, len(o.Embedding)), make([]float64, len(o.Classes))
	}
	for i, v := range o.Embedding {
		s.sum[i] += float64(v)
	}
	s.n++
	for c, p := range o.Classes {
		s.cls[c] += (float64(p) - s.cls[c]) / float64(s.n)
		s.l.pop[s.kind][c] += float64(p)
	}
	s.l.popN[s.kind]++
}

func (s *learnedState) Alike(o feedtracker.FeatureState) float64 {
	b, ok := o.(*learnedState)
	if !ok || s.n == 0 || b.n == 0 {
		return 0
	}
	var e, p []float32
	var norm float64
	for _, v := range b.sum {
		norm += v * v
	}
	for _, v := range b.sum {
		e = append(e, float32(v/math.Sqrt(norm)))
	}
	for _, v := range b.cls {
		p = append(p, float32(v))
	}
	cos, cl := s.against(s.kind, e, p)
	return s.score(s.kind, cos, cl)
}

func (s *learnedState) Join(o feedtracker.FeatureState) {
	b, ok := o.(*learnedState)
	if !ok || b.n == 0 {
		return
	}
	if s.n == 0 {
		s.sum, s.cls, s.n, s.kind = append([]float64(nil), b.sum...), append([]float64(nil), b.cls...), b.n, b.kind
		return
	}
	for i := range s.sum {
		s.sum[i] += b.sum[i]
	}
	n := float64(s.n + b.n)
	for c := range s.cls {
		s.cls[c] = (s.cls[c]*float64(s.n) + b.cls[c]*float64(b.n)) / n
	}
	s.n += b.n
}

// Say gives the network's likeliest classes for the track.
func (s *learnedState) Say() ([]feed.Guess, float64, float64) {
	if s.n == 0 {
		return nil, 0, 0
	}
	var g []feed.Guess
	for c, p := range s.cls {
		if p >= 0.1 {
			g = append(g, feed.Guess{Name: s.l.Model.Classes[c], Prob: math.Round(p*1000) / 1000})
		}
	}
	return g, 0, 0
}

func (s *learnedState) Clone() feedtracker.FeatureState {
	o := *s
	o.sum = append([]float64(nil), s.sum...)
	o.cls = append([]float64(nil), s.cls...)
	return &o
}

// MarshalBinary is the state at a handoff: the count of looks (uint16), the
// search mode, the mean direction of the embeddings as one signed byte each
// (in 1/127), and the mean class probabilities as one byte each (in 1/255).
func (s *learnedState) MarshalBinary() ([]byte, error) {
	b := binary.LittleEndian.AppendUint16(nil, uint16(min(s.n, math.MaxUint16)))
	b = append(b, byte(s.kind))
	var norm float64
	for _, v := range s.sum {
		norm += v * v
	}
	for _, v := range s.sum {
		b = append(b, byte(int8(math.Round(127*v/math.Max(math.Sqrt(norm), 1e-12)))))
	}
	for _, p := range s.cls {
		b = append(b, byte(math.Round(255*clamp(p, 0, 1))))
	}
	return b, nil
}

func (l *Learned) Receive(b []byte) (feedtracker.FeatureState, error) {
	ne, nc := l.Model.EmbedLen, len(l.Model.Classes)
	if len(b) != 3 && len(b) != 3+ne+nc {
		return nil, fmt.Errorf("hotstate: a learned state of %d bytes, not %d", len(b), 3+ne+nc)
	}
	s := &learnedState{l: l, n: int(binary.LittleEndian.Uint16(b)), kind: wire.Kind(b[2])}
	if len(b) == 3 {
		return s, nil
	}
	for i := range ne {
		s.sum = append(s.sum, float64(int8(b[3+i]))/127*float64(s.n))
	}
	for c := range nc {
		s.cls = append(s.cls, float64(b[3+ne+c])/255)
	}
	return s, nil
}
