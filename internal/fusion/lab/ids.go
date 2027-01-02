package lab

import (
	"cmp"
	"maps"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// IDWatch measures, round by round, the IDs that a user saw: for each true
// entity, the ID that holds most of its newest detections. It does so for the
// public IDs of the fusion, for the sampler's own entities, and for the tracks
// of the tracker.
type IDWatch struct {
	owner  map[string]string
	groups map[string]string
	window float64
	kinds  [3]*idKind
	rounds int
	// Trace, if set, keeps every sample: time, true entity, and its three IDs.
	Trace   bool
	Samples []IDSample
}

// IDSample is what one true entity was called after one round.
type IDSample struct {
	T      float64
	Entity string
	IDs    [3]string
}

// Kinds of ID that are compared.
var IDKinds = [3]string{"public", "internal", "tracker"}

type idKind struct {
	cur      map[string]string // true entity → its ID at its last sample
	switches map[string]int
	returns  map[string]int // switches back to an ID that it had before
	distinct map[string]map[string]bool
	samples  map[string]int
	byID     map[string]map[string]int // ID → true entity → samples
	pairs    [][2]string               // true entity and ID of each sample
	first    map[string]string         // detection → its ID at the first round after it came
}

// IDs starts to watch. window is how many seconds of newest detections say who
// an entity is now.
func (r *Recording) IDs(window float64) *IDWatch {
	w := &IDWatch{owner: r.Owner(), groups: r.Groups(), window: window}
	for i := range w.kinds {
		w.kinds[i] = &idKind{cur: map[string]string{}, switches: map[string]int{}, returns: map[string]int{}, distinct: map[string]map[string]bool{},
			samples: map[string]int{}, byID: map[string]map[string]int{}, first: map[string]string{}}
	}
	return w
}

// Look takes the measure after a round.
func (w *IDWatch) Look(e *fusion.Engine) {
	w.rounds++
	g := e.Graph
	from := g.Now - w.window
	type tally = map[string]int
	count := map[string]*[3]tally{}
	for _, n := range g.Nodes {
		p := n.Piece
		if p == nil || n.B.T < from || len(p.Hits) == 0 {
			continue
		}
		ids := [3]string{e.IDs.IDOf(n.Entity()), n.Entity().ID, p.Track}
		for _, h := range p.Hits {
			who := w.owner[h.ID]
			if who == "" {
				continue
			}
			for k, id := range ids {
				if id == "" {
					continue
				}
				if _, ok := w.kinds[k].first[h.ID]; !ok {
					w.kinds[k].first[h.ID] = id
				}
			}
			if h.Obs.T < from {
				continue
			}
			c := count[who]
			if c == nil {
				c = &[3]tally{{}, {}, {}}
				count[who] = c
			}
			for k, id := range ids {
				if id != "" {
					c[k][id]++
				}
			}
		}
	}
	for _, who := range slices.Sorted(maps.Keys(count)) {
		var sample IDSample
		for k, t := range count[who] {
			if len(t) == 0 {
				continue
			}
			best := ""
			for _, id := range slices.Sorted(maps.Keys(t)) {
				if best == "" || t[id] > t[best] {
					best = id
				}
			}
			s := w.kinds[k]
			if was, ok := s.cur[who]; ok && was != best {
				s.switches[who]++
				if s.distinct[who][best] {
					s.returns[who]++
				}
			}
			s.cur[who] = best
			if s.distinct[who] == nil {
				s.distinct[who] = map[string]bool{}
			}
			s.distinct[who][best] = true
			s.samples[who]++
			if s.byID[best] == nil {
				s.byID[best] = map[string]int{}
			}
			s.byID[best][who]++
			s.pairs = append(s.pairs, [2]string{who, best})
			sample.IDs[k] = best
		}
		if w.Trace {
			sample.T, sample.Entity = g.Now, who
			w.Samples = append(w.Samples, sample)
		}
	}
}

// IDScore is how one kind of ID held up over time.
type IDScore struct {
	Kind        string
	Entities    int     // true entities that were seen
	EntityHours float64 // of samples, one a round
	Switches    int     // changes of the ID that an entity had
	PerHour     float64 // of them, for each entity and hour
	Returns     int     // changes back to an ID that it had before
	Distinct    float64 // IDs that an entity had, on average
	Most        int     // and the most that one had
	Once        float64 // share of entities that kept one ID all the time
	IDs         int
	Purity      float64  // share of samples in which an ID was its main entity
	Impure      float64  // share of IDs, of those with 3 samples or more, under 0.9 of that
	OverTime    Identity // the samples scored like detections
	Issued      Identity // each detection with the ID it had at the first round after it came
	ByGroup     map[string]IDGroup
}

// IDGroup is the same for one group of entities.
type IDGroup struct {
	Entities int
	PerHour  float64
	Distinct float64
}

// Scores gives the results. every is the time between rounds, in seconds; r
// is the recording, for the detections.
func (w *IDWatch) Scores(r *Recording, every float64) []IDScore {
	var o []IDScore
	for k, s := range w.kinds {
		x := IDScore{Kind: IDKinds[k], Entities: len(s.samples), IDs: len(s.byID), ByGroup: map[string]IDGroup{}}
		type acc struct{ n, samples, switches, distinct int }
		groups := map[string]*acc{}
		once := 0
		for who, n := range s.samples {
			x.EntityHours += float64(n) * every / 3600
			x.Switches += s.switches[who]
			x.Returns += s.returns[who]
			d := len(s.distinct[who])
			x.Distinct += float64(d)
			x.Most = max(x.Most, d)
			if d == 1 {
				once++
			}
			g := groups[w.groups[who]]
			if g == nil {
				g = &acc{}
				groups[w.groups[who]] = g
			}
			g.n++
			g.samples += n
			g.switches += s.switches[who]
			g.distinct += d
		}
		x.PerHour = float64(x.Switches) / max(x.EntityHours, 1e-9)
		x.Distinct /= float64(max(1, x.Entities))
		x.Once = float64(once) / float64(max(1, x.Entities))
		all, pure, many, impure := 0, 0, 0, 0
		for _, by := range s.byID {
			n, top := 0, 0
			for _, c := range by {
				n += c
				top = max(top, c)
			}
			all, pure = all+n, pure+top
			if n >= 3 {
				many++
				if float64(top) < 0.9*float64(n) {
					impure++
				}
			}
		}
		x.Purity = float64(pure) / float64(max(1, all))
		x.Impure = float64(impure) / float64(max(1, many))
		x.OverTime = ScoreIdentity(s.pairs)
		x.Issued = ScoreIdentity(r.Pairs(s.first))
		for g, a := range groups {
			x.ByGroup[g] = IDGroup{a.n, float64(a.switches) / max(float64(a.samples)*every/3600, 1e-9), float64(a.distinct) / float64(max(1, a.n))}
		}
		o = append(o, x)
	}
	return o
}

// Flicker counts changes of identity that were undone soon.
type Flicker struct {
	Hours                             float64
	New, Splits, Merges, Backs, Ended int
	MergesUndone                      int // an ID merged into another came back within the hour
	SplitsUndone                      int // an ID split off went back into the one it came from within the hour
	Versions                          int
	MsPerRound                        float64 // that the registry took
}

// Flickers reads the log of a registry.
func Flickers(log []fusion.Event, within float64) Flicker {
	var f Flicker
	merged := map[string]fusion.Event{}
	split := map[string]fusion.Event{}
	for _, ev := range slices.SortedStableFunc(slices.Values(log), func(a, b fusion.Event) int { return cmp.Compare(a.T, b.T) }) {
		switch ev.Kind {
		case "new":
			f.New++
		case "split":
			f.Splits++
			split[ev.ID] = ev
		case "merge":
			f.Merges++
			if s, ok := split[ev.ID]; ok && s.Other == ev.Other && ev.T-s.T <= within {
				f.SplitsUndone++
			}
			merged[ev.ID] = ev
		case "back":
			f.Backs++
			if m, ok := merged[ev.ID]; ok && ev.T-m.T <= within {
				f.MergesUndone++
			}
		case "dormant":
			f.Ended++
		}
	}
	return f
}

// IDReport is all that is measured of IDs in one replay.
type IDReport struct {
	Name    string
	Hours   float64
	Hold    int
	HoldNew int
	Frozen  float64 // IDs that waited for Hold, for each round
	Mind    Mind
	Made    MindCount    // what the stand-in made the tracker do
	Cutter  fusion.Minds // what the fusion saw of it
	Scores  []IDScore
	Flicker Flicker
	// State is the size of the registry saved as JSON at the end, and IDs
	// how many IDs it knows.
	State, IDs int
	// With -ids-trace: every sample, and every change of identity.
	Samples []IDSample     `json:",omitempty"`
	Events  []fusion.Event `json:",omitempty"`
}
