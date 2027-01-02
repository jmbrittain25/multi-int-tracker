package fusion

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// A reader of many looks (package internal/hrr/multi) sees the radar looks of a
// piece together, rather than one at a time. It says three things, and each
// goes where the fusion had a word of its own already:
//
//   - Class and size. The library reads the same profiles one at a time, so the
//     two are mixed, not added: a share Class of the evidence comes from the
//     set, the rest from the library. Whatever the share, each look counts once.
//   - Whether two pieces are one entity: Same between their summaries, a term of
//     its own in the worth of a join (graph.go), limited like the other features.
//   - Whether a look is a false alarm. The gate judges each look alone; the set
//     judges it with the others. Their log odds are mixed in the same way, and a
//     look that is very probably noise leaves the evidence of its piece.

// MultiWeights say how much a reader of many looks counts, learned for each
// extractor (Learned.Multi).
type MultiWeights struct {
	Class float64 `json:"class"` // share of the class and size evidence of the looks that the set gives
	Same  float64 `json:"same"`  // weight of Extractor.Same in a join; 0 leaves it out
	Noise float64 `json:"noise"` // share of the log odds of a false alarm that the set gives
	// NoiseScale and NoiseBias set the mixed log odds right where the gate is not
	// (it was taught other noise): scale times the mix, plus bias. A scale of 0
	// stands for 1.
	NoiseScale float64 `json:"noise_scale,omitempty"`
	NoiseBias  float64 `json:"noise_bias,omitempty"`
}

// falseProb is the probability of a false alarm by the gate and the set.
func (w *MultiWeights) falseProb(gate, set float64) float64 {
	k := w.NoiseScale
	if k == 0 {
		k = 1
	}
	return 1 / (1 + math.Exp(-(k*(1-w.Noise)*odds(gate) + k*w.Noise*odds(set) + w.NoiseBias)))
}

// odds is the log odds of a probability, kept within four in ten thousand of
// certainty.
func odds(p float64) float64 { return logit(clamp(p, 1e-4, 1-1e-4)) }

// DefaultMultiWeights apply to an extractor that nothing was learned for.
var DefaultMultiWeights = MultiWeights{Class: 0.5, Noise: 0.5}

// WeightsFor are the weights learned for an extractor, or the defaults.
func (l *Learned) WeightsFor(name string) MultiWeights {
	if w, ok := l.Multi[name]; ok {
		return w
	}
	return DefaultMultiWeights
}

// multiLook is the extractor in use, with its weights.
type multiLook struct {
	Name string
	X    multi.Extractor
	W    MultiWeights
}

// multiCost counts what reading looks together costs. It is kept in the graph,
// so that a snapshot holds it.
type multiCost struct {
	sets, looks, nanos atomic.Int64 // summaries of pieces made, looks in them, time in reading sets
	entities           atomic.Int64 // summaries of entities made
	joins, compared    atomic.Int64 // join terms asked for, and of those not known already
}

// MultiCost says what reading looks together has cost so far.
type MultiCost struct {
	Sets     int64   // summaries of pieces made
	Looks    float64 // in a summary of a piece, on average
	Entities int64   // summaries of entities made
	Seconds  float64 // in reading sets: making looks, Summarize and evidence, summed over all processors
	Joins    int64   // join terms that the sampler asked for
	Compared int64   // of those, how many called Same; the others were known
	// Revised counts verdicts on false alarms that reading looks together changed,
	// and of those the ones that it made probably false; filled in by the caller.
	Revised, RevisedFlagged int
}

// MultiCost says what reading looks together has cost so far.
func (e *Engine) MultiCost() MultiCost {
	if e.ml == nil {
		return MultiCost{}
	}
	c := &e.Graph.mlCost
	n := c.sets.Load()
	return MultiCost{Sets: n, Entities: c.entities.Load(), Looks: float64(c.looks.Load()) / float64(max(1, n)), Seconds: float64(c.nanos.Load()) / 1e9,
		Joins: c.joins.Load(), Compared: c.compared.Load()}
}

// newMultiLook finds the extractor of that name; "" and "off" mean none.
func newMultiLook(name string, l *Learned) (*multiLook, error) {
	if name == "" || name == "off" {
		return nil, nil
	}
	x, ok := multi.Lookup(name)
	if !ok {
		return nil, fmt.Errorf("no reader of many looks called %q; there are %v", name, multi.Names())
	}
	return &multiLook{Name: name, X: x, W: l.WeightsFor(name)}, nil
}

const (
	setLooks  = 128  // most looks of a piece that are read together
	dropNoise = 0.95 // a look this likely a false alarm says nothing of its piece
)

// setOf is what the extractor said of the looks of a piece, or of an entity.
type setOf struct {
	key uint64 // of the looks that it read: the same key, the same summary
	Sum multi.Summary
	ev  Evidence // class and size; nil if the summary says neither
	// kept are a few looks of a piece, from different sides, that stay when its
	// profiles are let go: an entity reads those of all its pieces together.
	kept []kept
}

// kept is a look without its power, which is kept in decibels to take less room.
type kept struct {
	Look multi.Look
	DB   []float32
}

const (
	keptLooks   = 6  // of each piece, for its entity
	entityLooks = 64 // most looks of an entity that are read together
)

// keepSides chooses the looks of a piece that its entity will read: the clearest
// in each sixth of the folded aspect, none that is more likely noise than not.
func keepSides(looks []multi.Look, hits []*Hit, s *multi.Summary) []kept {
	var best [keptLooks]int
	for i := range best {
		best[i] = -1
	}
	for i := range looks {
		q := hits[i].bogus
		if len(s.NoiseProb) == len(looks) {
			q = max(q, s.NoiseProb[i])
		}
		if q > 0.5 {
			continue
		}
		b := min(keptLooks-1, int(looks[i].Folded()/(180/keptLooks)))
		if best[b] < 0 || looks[i].SNR > looks[best[b]].SNR {
			best[b] = i
		}
	}
	var o []kept
	for _, i := range best {
		if i >= 0 {
			l := looks[i]
			l.Power = nil
			o = append(o, kept{l, slices.Clone(hits[i].raw.HRR.Profile)})
		}
	}
	slices.SortFunc(o, func(a, b kept) int { return cmp.Compare(a.Look.T, b.Look.T) })
	return o
}

// look is the kept look with its power again.
func (k *kept) look() multi.Look {
	l := k.Look
	l.Power = power(k.DB)
	return l
}

// power turns decibels into power, ten times faster than math.Pow does.
func power(db []float32) []float64 {
	o := make([]float64, len(db))
	for i, v := range db {
		o[i] = math.Exp(float64(v) * (math.Ln10 / 10))
	}
	return o
}

// lookAt is the look of a hit whose target heads along courseDeg. Its power is
// worked out once, while its piece is open, because that is most of the cost of
// reading a set again; each look gets a copy of its own.
func (h *Hit) lookAt(courseDeg, sigmaDeg float64) multi.Look {
	d := *h.raw
	d.HRR.Profile = nil
	l := multi.FromDetection(&d, courseDeg, sigmaDeg)
	if h.power == nil {
		h.power = power(h.raw.HRR.Profile)
	}
	l.Power = slices.Clone(h.power)
	return l
}

// readSet reads the looks of the piece together, unless they are the ones read
// last time. It gives each hit its probability of a false alarm.
func (p *Piece) readSet(m *multiLook, c *multiCost) {
	defer p.judgeRest(m)
	idx := make([]int, 0, len(p.Hits))
	for i, h := range p.Hits {
		if h.raw != nil && h.look != nil {
			idx = append(idx, i)
		}
	}
	if len(idx) == 0 {
		return // what was read stays
	}
	if len(idx) > setLooks { // evenly over the time
		o := make([]int, setLooks)
		for j := range o {
			o[j] = idx[j*(len(idx)-1)/(setLooks-1)]
		}
		idx = o
	}
	f := fnv.New64a()
	var b [8]byte
	for _, i := range idx {
		h := p.Hits[i]
		f.Write([]byte(h.ID))
		u := math.Float64bits(h.course)
		for k := range b {
			b[k] = byte(u >> (8 * k))
		}
		f.Write(b[:])
	}
	key := f.Sum64()
	if p.set != nil && p.set.key == key {
		return
	}
	t := time.Now()
	looks := make([]multi.Look, len(idx))
	for j, i := range idx {
		h := p.Hits[i]
		looks[j] = h.lookAt(h.course*180/math.Pi, h.look.Doubt)
	}
	s := &setOf{key: key, Sum: m.X.Summarize(looks)}
	c.sets.Add(1)
	c.looks.Add(int64(len(looks)))
	s.ev = setEvidence(&s.Sum)
	hits := make([]*Hit, len(idx))
	for j, i := range idx {
		hits[j] = p.Hits[i]
	}
	s.kept = keepSides(looks, hits, &s.Sum)
	c.nanos.Add(int64(time.Since(t)))
	p.set = s
	if len(s.Sum.NoiseProb) == len(idx) {
		for j, i := range idx {
			h := p.Hits[i]
			h.setNoise = s.Sum.NoiseProb[j]
			h.noise = m.W.falseProb(h.bogus, h.setNoise)
			h.judged = true
		}
	}
}

// judgeRest judges the hits that no set has read (left out of a long piece,
// or with no profile or no course) by the gate alone, set right as the others
// are, so that all hits of a piece are on one scale.
func (p *Piece) judgeRest(m *multiLook) {
	for _, h := range p.Hits {
		if !h.judged {
			h.setNoise = h.bogus
			h.noise = m.W.falseProb(h.bogus, h.bogus)
			h.judged = true
		}
	}
}

// mixOdds mixes two probabilities in log odds: w of b, the rest of a.
func mixOdds(a, b, w float64) float64 {
	m := MultiWeights{Noise: w}
	return m.falseProb(a, b)
}

// FalseProb is the probability that the hit is a false alarm: of the gate, or,
// once its piece was read as a set, of both.
func (h *Hit) FalseProb() float64 {
	if h.judged {
		return h.noise
	}
	return h.bogus
}

// setEvidence turns a summary into evidence on cells. ClassLL says which class;
// length and width then say which size within the class, so that the size is
// not counted twice when the class likelihood holds it already. Without ClassLL,
// the size alone says what it can of the class.
func setEvidence(s *multi.Summary) Evidence {
	hasClass := len(s.ClassLL) == len(class.All)
	hasLen := !math.IsNaN(s.Length) && s.LengthSigma > 0
	hasWid := !math.IsNaN(s.Width) && s.WidthSigma > 0
	if !hasClass && !hasLen && !hasWid {
		return nil
	}
	e := NewEvidence()
	for i, c := range Cells {
		v := 0.0
		if hasLen {
			v += robust(c.Length-s.Length, s.LengthSigma, 0.05, 300)
		}
		if hasWid {
			v += robust(c.Width-s.Width, s.WidthSigma, 0.05, 80)
		}
		e[i] = v
	}
	if !hasClass {
		return e
	}
	other := math.Inf(-1) // as likely as the classes are on average
	top := math.Inf(-1)
	for _, v := range s.ClassLL {
		if !math.IsNaN(v) {
			other = addLog(other, v)
			top = max(top, v)
		}
	}
	other -= math.Log(float64(len(s.ClassLL)))
	k := len(scales)
	for c := range Classes {
		ll := other
		if c < len(class.All) && !math.IsNaN(s.ClassLL[c]) {
			ll = s.ClassLL[c]
		}
		ll = max(ll, top-50) // no class is ruled out for good
		// The size within the class, against the prior of sizes in it.
		norm := math.Inf(-1)
		for j := range k {
			norm = addLog(norm, logPrior[c*k+j]+e[c*k+j])
		}
		was := math.Inf(-1)
		for j := range k {
			was = addLog(was, logPrior[c*k+j])
		}
		for j := range k {
			e[c*k+j] = ll + e[c*k+j] - (norm - was)
		}
	}
	return e
}

// looks is what was read of the looks of the node together, or nil.
func (n *Node) looks() *setOf {
	if n.Piece == nil {
		return nil
	}
	return n.Piece.set
}

type sameMemo struct {
	a, b uint64 // keys of the sets
	v    float64
}

// setSame is what the extractor says of two nodes being one entity, limited as
// features are, or 0 if either has no set.
func (g *Graph) setSame(a, b *Node) float64 {
	sa, sb := a.looks(), b.looks()
	if sa == nil || sb == nil {
		return 0
	}
	g.mlCost.joins.Add(1)
	if m, ok := b.same[a]; ok && m.a == sa.key && m.b == sb.key {
		return m.v
	}
	g.mlCost.compared.Add(1)
	v := clamp(g.ml.X.Same(&sa.Sum, &sb.Sum), -maxFeature, maxFeature)
	if math.IsNaN(v) {
		v = 0
	}
	if b.same == nil {
		b.same = map[*Node]sameMemo{}
	}
	b.same[a] = sameMemo{sa.key, sb.key, v}
	return v
}

// sameChain adds setSame over the joins of a chain of nodes: each node with a
// set is held against the last one before it that has one.
func (g *Graph) sameChain(nodes []*Node) float64 {
	var prev *Node
	s := 0.0
	for _, n := range nodes {
		if n.looks() == nil {
			continue
		}
		if prev != nil {
			s += g.setSame(prev, n)
		}
		prev = n
	}
	return s
}

// joinsBySet says whether the join term is on.
func (g *Graph) joinsBySet() bool { return g.ml != nil && g.ml.W.Same != 0 && g.Use.Features }

// MultiLook names the reader of many looks in use, or "".
func (e *Engine) MultiLook() string {
	if e.ml == nil {
		return ""
	}
	return e.ml.Name
}

// MultiWeights are those in use.
func (e *Engine) MultiWeights() MultiWeights {
	if e.ml == nil {
		return MultiWeights{}
	}
	return e.ml.W
}

// revise notes the verdicts on false alarms that reading the looks of a piece
// together has changed.
func (e *Engine) revise(p *Piece) {
	for _, h := range p.Hits {
		if !h.judged {
			continue
		}
		was, q := h.said, h.noise
		if was == 0 {
			was = h.bogus // what the gate told
		}
		if math.Abs(q-was) < 0.05 && q > 0.5 == (was > 0.5) {
			continue
		}
		h.said = q
		v := Verdict{ID: h.ID, FalseProb: math.Round(q*1000) / 1000, Domain: kindOf(h).String(), Flags: []string{"looks_together"},
			Revised: true, Lon: h.Obs.Lon, Lat: h.Obs.Lat}
		if q > 0.5 {
			v.Flags = append(v.Flags, "probably_false")
		}
		e.revised = append(e.revised, v)
	}
}

// Revised gives the verdicts on false alarms that changed since the last call,
// because the looks of a piece were read together. They come after the verdicts
// of the gate on the same detections, and stand instead of them.
func (e *Engine) Revised() []Verdict {
	v := e.revised
	e.revised = nil
	return v
}

// GateProb is the probability of a false alarm by the gate alone.
func (h *Hit) GateProb() float64 { return h.bogus }

// ForgetSetTime sets the time spent reading sets of looks to zero. It is a
// measurement, not state: two runs of the same differ in it.
func (e *Engine) ForgetSetTime() { e.Graph.mlCost.nanos.Store(0) }

// entityKey stands for the sets of the nodes of an entity, 0 if fewer than two
// have looks kept.
func entityKey(e *Entity) uint64 {
	f := fnv.New64a()
	var b [8]byte
	n := 0
	for _, x := range e.Nodes {
		s := x.looks()
		if s == nil || len(s.kept) == 0 {
			continue
		}
		n++
		for k := range b {
			b[k] = byte(s.key >> (8 * k))
		}
		f.Write(b[:])
	}
	if n < 2 {
		return 0
	}
	return f.Sum64()
}

// readEntities reads the kept looks of all pieces of each entity together,
// where the entity changed since. Joined pieces have seen more sides.
func (e *Engine) readEntities() {
	g := e.Graph
	var todo []*Entity
	var keys []uint64
	for _, x := range g.sorted() {
		k := entityKey(x)
		if k == 0 {
			x.looks = nil
			continue
		}
		if x.looks == nil || x.looks.key != k {
			todo, keys = append(todo, x), append(keys, k)
		}
	}
	parallel(len(todo), func(i int) {
		x := todo[i]
		var ks []*kept
		for _, n := range x.Nodes {
			if s := n.looks(); s != nil {
				for j := range s.kept {
					ks = append(ks, &s.kept[j])
				}
			}
		}
		if len(ks) > entityLooks { // evenly over the time
			o := make([]*kept, entityLooks)
			for j := range o {
				o[j] = ks[j*(len(ks)-1)/(entityLooks-1)]
			}
			ks = o
		}
		t := time.Now()
		looks := make([]multi.Look, len(ks))
		for j, k := range ks {
			looks[j] = k.look()
		}
		s := &setOf{key: keys[i], Sum: e.ml.X.Summarize(looks)}
		s.ev = setEvidence(&s.Sum)
		g.mlCost.nanos.Add(int64(time.Since(t)))
		g.mlCost.entities.Add(1)
		x.looks = s
	})
}

// entityEvidence is what the entity's looks read together say, in place of what
// those of its pieces said each on their own; nil if that is nothing.
func (g *Graph) entityEvidence(x *Entity) Evidence {
	if g.ml == nil || x.looks == nil || x.looks.ev == nil || x.looks.key != entityKey(x) {
		return nil
	}
	d := slices.Clone(x.looks.ev)
	for _, n := range x.Nodes {
		if s := n.looks(); s != nil && s.ev != nil {
			d.Add(s.ev, -1)
		}
	}
	for i := range d {
		d[i] *= g.ml.W.Class
	}
	return d
}
