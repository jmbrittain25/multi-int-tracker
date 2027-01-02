package fusion

import (
	"math"
	"slices"
	"sort"
)

// Settings that a person left open are learned from the fusion's own evidence,
// without the truth. Entities that report themselves are the teacher: their
// reports say which radar pieces are of them, whatever the matching made of it.
//
//   - Return gaps. Two pieces in a row that both lie under the reports of one
//     address are one entity, and the time between them is how long radar did
//     not see it. Their spread, by level, gives the horizon: the quantile
//     Learn.HorizonQuantile of these gaps.
//   - Joins. For such a piece, the model gives each of the pieces that it may go
//     on from a probability, as it would without the reports. The one under the
//     same address is right, those of other entities are wrong. How often joins
//     stated at each probability are right gives the threshold: the stated
//     probability at which they are right Learn.Precision of the time.
//
// Every sample counts for global, its domain, and the type and class that its
// entity is surely of. A level with few samples leans on the one above it.
// Evidence loses weight with age (Learn.HalfLife), so that what is learned
// follows what the fusion sees now. A piece counts once, after Learn.Settle.
//
// The bias is plain: things that report are not like things that don't. Ships
// and airliners report, most cars don't. Classes that never report learn
// nothing of their own and take what their type, domain or global learned.

// SettingsState is what was learned, to start the next run from. It is a small
// JSON file, kept like the trust in the feeds.
type SettingsState struct {
	Version int               `json:"version"`
	At      float64           `json:"at"`   // data time of the newest evidence, Unix seconds
	Span    float64           `json:"span"` // seconds of data seen, over all runs
	Levels  map[string]*Tally `json:"levels"`
	Learned map[string]Learnt `json:"learned"` // what follows from it, for people to read
}

const settingsVersion = 1

// Tally is the evidence of one level.
type Tally struct {
	Gaps   []float64 `json:"gaps"`   // weight of return gaps by bin of GapEdges
	Stated []float64 `json:"stated"` // weight of judged joins by tenth of stated probability
	Right  []float64 `json:"right"`  // of these, the right ones
	Sum    []float64 `json:"sum"`    // of the stated probabilities, for the mean of each bin
}

// GapEdges divide return gaps, in seconds: from 2 minutes to two weeks, in
// steps of a factor of about 1.4. A gap below the first edge is no return.
var GapEdges = func() []float64 {
	var o []float64
	for x := 120.0; x < 15*86400; x *= math.Sqrt2 {
		o = append(o, math.Round(x))
	}
	return o
}()

const joinBins = 10

// leastSpan is how much data must have been seen to learn a horizon: before,
// long gaps have had no time to show.
const leastSpan = 12 * 3600

func newTally() *Tally {
	return &Tally{Gaps: make([]float64, len(GapEdges)), Stated: make([]float64, joinBins), Right: make([]float64, joinBins), Sum: make([]float64, joinBins)}
}

// Tuner learns settings as the fusion runs.
type Tuner struct {
	State *SettingsState
	set   *Settings
	next  float64 // data time of the next update
	began float64 // data time of the first round
	last  float64 // and of the last update
	// Counted says how many samples went in: return gaps and judged joins.
	Counted [2]int
	// Freeze keeps the learned settings as they were at the start.
	Freeze bool
}

// NewTuner starts from what was learned before, if anything, and hands what
// follows from it to the settings.
func NewTuner(s *Settings, before *SettingsState) *Tuner {
	t := &Tuner{set: s, State: &SettingsState{Version: settingsVersion, Levels: map[string]*Tally{}}}
	if before != nil && before.Version == settingsVersion {
		t.State.At, t.State.Span = before.At, before.Span
		for k, v := range before.Levels {
			c := &Tally{slices.Clone(v.Gaps), slices.Clone(v.Stated), slices.Clone(v.Right), slices.Clone(v.Sum)}
			if len(c.Gaps) == len(GapEdges) && len(c.Stated) == joinBins && len(c.Right) == joinBins && len(c.Sum) == joinBins {
				t.State.Levels[k] = c
			}
		}
	}
	t.derive()
	return t
}

func (t *Tuner) tally(level string) *Tally {
	x := t.State.Levels[level]
	if x == nil {
		x = newTally()
		t.State.Levels[level] = x
	}
	return x
}

// teach takes the evidence of the pieces of an entity that have settled by
// now, or of all of them.
func (t *Tuner) teach(g *Graph, x *Entity, now float64, all bool) {
	settle := float64(t.set.Learn.Settle)
	s := x.Stream
	var levels []string
	for i, b := range x.Nodes {
		if b.taught || !all && b.B.T > now-settle {
			continue
		}
		b.taught = true
		if s == nil || s.doubted || b.Piece == nil || !g.anchored(b, s) {
			continue
		}
		var p *Node // what it goes on from; nil if it is the first
		if i > 0 {
			if p = x.Nodes[i-1]; p.Piece == nil || !g.anchored(p, s) {
				continue // that may or may not be right: no evidence
			}
		}
		if levels == nil {
			levels = g.Settings.chain(x.Domain(), g.Beliefs(x).Class)
		}
		if gap := b.A.T - p.endOr(b.A.T); gap >= GapEdges[0] {
			// Long gaps have had less time to show: weigh each by how
			// much of the time seen so far could have shown it.
			w := 1 / clamp(1-(gap+settle)/max(now-t.began, 1), 0.2, 1)
			k := sort.SearchFloat64s(GapEdges, gap+1e-9) - 1
			for _, l := range levels {
				t.tally(l).Gaps[k] += w
			}
			t.Counted[0]++
		}
		t.judge(g, b, p, x, levels)
	}
}

func (n *Node) endOr(t float64) float64 {
	if n == nil {
		return t
	}
	return n.B.T
}

// anchored says that a node lies under the reports of a stream.
func (g *Graph) anchored(n *Node, s *Stream) bool {
	return slices.Contains(s.fitting, n) && g.fit(n, s).inside
}

// judge scores the choices of what node b goes on from, as the model sees them
// without reports and at a threshold of 0.5. p is the right one; if it is nil
// or not among them, all are wrong.
func (t *Tuner) judge(g *Graph, b, p *Node, x *Entity, levels []string) {
	v := make([]float64, len(b.preds))
	total := 1.0 // b is new
	for i, e := range b.preds {
		v[i] = e.kin + g.L.Join
		if g.Use.Features {
			v[i] += g.L.Feature * clamp(g.pair(e.from, b), -maxFeature, maxFeature)
		}
		v[i] = clamp(v[i], -30, 30)
		total += math.Exp(v[i])
	}
	for i, e := range b.preds {
		right := e.from == p
		if !right && e.from.ent == x {
			continue // of the same entity, but not right before it: no mistake of identity
		}
		stated := math.Exp(v[i]) / total
		k := min(joinBins-1, int(stated*joinBins))
		for _, l := range levels {
			y := t.tally(l)
			y.Stated[k]++
			y.Sum[k] += stated
			if right {
				y.Right[k]++
			}
		}
		t.Counted[1]++
	}
}

// Run takes what has settled, and every so often brings the learned settings up
// to date. It says whether they changed.
func (t *Tuner) Run(g *Graph, now float64) bool {
	if t.began == 0 {
		t.began = now
	}
	for e := range g.Entities {
		if e.Stream != nil {
			t.teach(g, e, now, false)
		}
	}
	if t.next == 0 {
		t.next = now + float64(t.set.Learn.Every)
	}
	if now < t.next {
		return false
	}
	t.next += float64(t.set.Learn.Every)
	if t.State.At > 0 && now > t.State.At {
		f := math.Pow(0.5, (now-t.State.At)/float64(t.set.Learn.HalfLife))
		for _, y := range t.State.Levels {
			for _, s := range [][]float64{y.Gaps, y.Stated, y.Right, y.Sum} {
				for i := range s {
					s[i] *= f
				}
			}
		}
	}
	t.State.Span += now - max(t.last, t.began)
	t.last = now
	t.State.At = max(t.State.At, now)
	if t.Freeze {
		return false
	}
	was := t.State.Learned
	t.derive()
	return !mapsEqual(was, t.State.Learned)
}

func mapsEqual(a, b map[string]Learnt) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

// derive works out the learned settings of every level from its evidence and
// that of the levels above it, and hands them to the settings.
func (t *Tuner) derive() {
	o := map[string]Learnt{}
	l := t.set.Learn
	tb := t.set.table
	gaps := make([][]float64, len(tb.levels)) // smoothed, as shares
	right := make([][]float64, len(tb.levels))
	for i := range tb.levels {
		lv := &tb.levels[i]
		y := t.State.Levels[lv.name]
		if y == nil {
			y = newTally()
		}
		var pg, pr []float64
		if lv.parent >= 0 {
			pg, pr = gaps[lv.parent], right[lv.parent]
		}
		own := 0.0
		g := slices.Clone(y.Gaps)
		for k := range g {
			own += y.Gaps[k]
			if pg != nil {
				g[k] += l.Prior * pg[k]
			}
		}
		gaps[i] = share(g)
		r := make([]float64, joinBins)
		judged := 0.0
		for k := range r {
			judged += y.Stated[k]
			prior, w := float64(k)/joinBins+0.05, 1.0 // with nothing better: as stated
			if pr != nil {
				prior, w = pr[k], l.Prior/joinBins
			}
			r[k] = (y.Right[k] + w*prior) / (y.Stated[k] + w)
		}
		right[i] = r
		var x Learnt
		x.Gaps, x.Joins = round(own, 1), round(judged, 1)
		if own >= l.Least && t.State.Span >= leastSpan {
			x.Horizon = clamp(quantile(gaps[i], l.HorizonQuantile), float64(l.Horizons[0]), float64(l.Horizons[1]))
			x.Horizon = math.Round(x.Horizon/60) * 60
		}
		if judged >= l.Least {
			x.Threshold = round(clamp(crossing(y, r, l.Precision), l.Thresholds[0], l.Thresholds[1]), 3)
		}
		if x.Horizon > 0 || x.Threshold > 0 {
			o[lv.name] = x
		}
	}
	t.State.Learned = o
	if err := t.set.Use(o); err != nil {
		panic(err) // learned values are always in range
	}
}

func share(x []float64) []float64 {
	total := 0.0
	for _, v := range x {
		total += v
	}
	o := make([]float64, len(x))
	if total == 0 {
		return o
	}
	for i, v := range x {
		o[i] = v / total
	}
	return o
}

// quantile of a distribution over the gap bins, even in the log within a bin.
func quantile(p []float64, q float64) float64 {
	c := 0.0
	for k, v := range p {
		if c+v >= q && v > 0 {
			lo := GapEdges[k]
			hi := lo * math.Sqrt2
			if k+1 < len(GapEdges) {
				hi = GapEdges[k+1]
			}
			return lo * math.Pow(hi/lo, (q-c)/v)
		}
		c += v
	}
	return GapEdges[len(GapEdges)-1]
}

// crossing is the stated probability at which joins are right a given share of
// the time, once the share is made to rise with the stated probability.
func crossing(y *Tally, r []float64, want float64) float64 {
	// Pool adjacent bins that fall (pool adjacent violators), by weight.
	type block struct{ w, r, at float64 }
	var bs []block
	for k := range r {
		w := y.Stated[k] + 1
		at := float64(k)/joinBins + 0.05
		if y.Stated[k] > 0 {
			at = y.Sum[k] / y.Stated[k]
		}
		bs = append(bs, block{w, r[k], at})
		for len(bs) > 1 && bs[len(bs)-2].r > bs[len(bs)-1].r {
			a, b := bs[len(bs)-2], bs[len(bs)-1]
			w := a.w + b.w
			bs = append(bs[:len(bs)-2], block{w, (a.r*a.w + b.r*b.w) / w, (a.at*a.w + b.at*b.w) / w})
		}
	}
	if bs[0].r >= want {
		return 0
	}
	for i := 1; i < len(bs); i++ {
		a, b := bs[i-1], bs[i]
		if b.r >= want {
			return a.at + (want-a.r)/(b.r-a.r)*(b.at-a.at)
		}
	}
	return 1
}
