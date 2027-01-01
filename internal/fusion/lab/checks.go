package lab

import (
	"math"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Checks says how well the consistency checks found what was made false.
type Checks struct {
	// Kinds holds the scores by kind of lie.
	Kinds map[string]*LieScore
	// Trust is what the checks believed of each feed and claim at the end.
	Trust map[string]float64
	// Offsets compares the estimated errors of sensors with those given to them.
	Offsets []OffsetScore
	// Classifiers says of each, by feed and sensor, how sure it said it was and
	// how often it was right: as the checks estimated it, and by the truth.
	Classifiers map[string]ClassifierScore
	// History is the trust of each feed and claim as it was learned, every ten
	// minutes.
	History []feed.TrustAt `json:",omitempty"`
	// Streams counts the entities that hold reports and radar detections, and
	// those where both are of the same thing: the harm that false reports do to
	// the fused picture.
	Streams Match
}

// LieScore says how well one kind of lie was found.
type LieScore struct {
	Liars    int     // that told it in at least three reports that came in (changes: and were heard before)
	Found    int     // of those, the ones that a finding of this kind is about
	Findings int     // of this kind that stand at the end
	Right    int     // of those, the ones about something that does lie so
	Delay    float64 // median hours from the first such report to the finding
}

// OffsetScore compares an estimated error with the true one.
type OffsetScore struct {
	Feed, Sensor        string
	TrueEast, TrueNorth float64
	East, North         float64
	Sigma               float64
	N                   int
	Applied             bool
}

// ClassifierScore is how sure a classifier says it is and how often it is right.
type ClassifierScore struct {
	Said, Estimated, Truly float64
	N                      int
	// Of the words that the checks judged, those judged wrong that were right
	// and those judged right that were wrong, by the truth: the faults of the
	// judging itself.
	Blamed, Credited int
	// Judged counts the words judged, by what they were held against.
	Judged map[string]int `json:",omitempty"`
}

// address leaves out the system of a source.
func address(source string) string {
	if i := strings.IndexByte(source, ':'); i >= 0 {
		return source[i+1:]
	}
	return source
}

// Checked scores the checks of an engine that has seen the whole recording.
func (r *Recording) Checked(e *fusion.Engine) *Checks {
	c := e.Checks()
	if c == nil {
		return nil
	}
	o := &Checks{Kinds: map[string]*LieScore{}, Trust: map[string]float64{}, Classifiers: map[string]ClassifierScore{}}
	tf := c.TrustFile(float64(r.End.Unix()))
	for _, x := range tf.Feeds {
		o.Trust[x.Feed+" "+x.Claim] = x.Trust
	}
	o.History = tf.History
	// Who told what in how many reports, and from when.
	type told struct {
		n     int
		first float64
	}
	heard := map[[2]string]*told{} // by entity and kind
	before := map[string]float64{} // by entity: the first report without a lie
	for i := range r.Items {
		it := &r.Items[i]
		if it.Report == nil || len(it.Entities) == 0 {
			continue
		}
		if !strings.Contains(it.Note, "lie:"+feed.IDChange) && !strings.Contains(it.Note, "lie:"+feed.CopiedID) {
			at := float64(it.Report.Collected.UnixMilli()) / 1000
			if t, ok := before[it.Entities[0]]; !ok || at < t {
				before[it.Entities[0]] = at
			}
		}
		if it.Note == "" {
			continue
		}
		for _, n := range strings.Fields(it.Note) {
			kind, ok := strings.CutPrefix(n, "lie:")
			if !ok {
				continue
			}
			k := [2]string{it.Entities[0], kind}
			t := heard[k]
			if t == nil {
				t = &told{first: math.Inf(1)}
				heard[k] = t
			}
			t.n++
			t.first = min(t.first, float64(it.Report.Collected.UnixMilli())/1000)
		}
	}
	kinds := []string{feed.FalsePosition, feed.CopiedID, feed.IDChange, feed.FalseType}
	for _, k := range kinds {
		o.Kinds[k] = &LieScore{}
	}
	// Who sent what under which address, and which lies it told there.
	sent := map[string]map[[2]string]bool{} // by source: entity and kind of lie, "" for none
	for i := range r.Items {
		it := &r.Items[i]
		if it.Report == nil || len(it.Entities) == 0 {
			continue
		}
		source := it.Report.System + ":" + it.Report.Address
		m := sent[source]
		if m == nil {
			m = map[[2]string]bool{}
			sent[source] = m
		}
		m[[2]string{it.Entities[0], ""}] = true
		for _, n := range strings.Fields(it.Note) {
			if kind, ok := strings.CutPrefix(n, "lie:"); ok {
				m[[2]string{it.Entities[0], kind}] = true
			}
		}
	}
	// Which lies a finding is about. A thing that takes another's address has
	// changed its own, so a finding of a change is right about a copy too.
	about := func(f *feed.Finding) [][2]string {
		var m [][2]string
		for k := range sent[f.Source] {
			switch {
			case f.Kind == feed.IDChange && (k[1] == feed.IDChange || k[1] == feed.CopiedID):
				if f.Other != "" && !sent[f.Other][[2]string{k[0], ""}] {
					continue // the old address was another's
				}
			case k[1] != f.Kind:
				continue
			}
			m = append(m, k)
		}
		return m
	}
	born := c.Born()
	found := map[[2]string]float64{}
	for _, f := range c.Findings() {
		s := o.Kinds[f.Kind]
		if s == nil || f.Withdrawn {
			continue
		}
		s.Findings++
		m := about(&f)
		if len(m) > 0 {
			s.Right++
		}
		for _, k := range m {
			if t, ok := found[k]; !ok || born[f.ID] < t {
				found[k] = born[f.ID]
			}
		}
	}
	delays := map[string][]float64{}
	for k, t := range heard {
		s := o.Kinds[k[1]]
		if s == nil || t.n < 3 {
			continue
		}
		// A change can only be seen where the old address was heard first.
		if was, ok := before[k[0]]; k[1] == feed.IDChange && (!ok || was >= t.first) {
			continue
		}
		s.Liars++
		if at, ok := found[k]; ok {
			s.Found++
			delays[k[1]] = append(delays[k[1]], (at-t.first)/3600)
		}
	}
	for k, d := range delays {
		slices.Sort(d)
		o.Kinds[k].Delay = d[len(d)/2]
	}

	// Offsets.
	truly := map[string]feed.SensorOffset{}
	for _, x := range r.Offsets {
		truly[x.Feed+"/"+x.Sensor] = x
	}
	seen := map[string]bool{}
	for _, x := range c.Offsets() {
		k := x.Feed + "/" + x.Source
		seen[k] = true
		t := truly[k]
		o.Offsets = append(o.Offsets, OffsetScore{Feed: x.Feed, Sensor: x.Source, TrueEast: t.East, TrueNorth: t.North,
			East: x.East, North: x.North, Sigma: x.Sigma, N: x.N, Applied: x.Applied})
	}
	for _, x := range r.Offsets {
		if k := x.Feed + "/" + x.Sensor; !seen[k] && math.Hypot(x.East, x.North) > 0 {
			o.Offsets = append(o.Offsets, OffsetScore{Feed: x.Feed, Sensor: x.Sensor, TrueEast: x.East, TrueNorth: x.North})
		}
	}

	// Classifiers, against the truth.
	right := map[string][2]int{}
	for i := range r.Items {
		it := &r.Items[i]
		var key string
		var hit bool
		switch {
		case it.Classified != nil && len(it.Entities) > 0 && len(it.Classified.Classes) > 0:
			b := r.Beings[it.Entities[0]]
			if b == nil {
				continue
			}
			key, hit = feed.Classification+"/"+it.Classified.Sensor, it.Classified.Classes[0].Name == b.Class
		default:
			continue
		}
		x := right[key]
		x[1]++
		if hit {
			x[0]++
		}
		right[key] = x
	}
	truth := map[string]bool{} // by classification: whether its likeliest answer is right
	for i := range r.Items {
		it := &r.Items[i]
		if x := it.Classified; x != nil && len(it.Entities) > 0 && len(x.Classes) > 0 {
			if b := r.Beings[it.Entities[0]]; b != nil {
				truth[x.ID] = x.Classes[0].Name == b.Class
			}
		}
	}
	for k, v := range c.Classifiers() {
		s := ClassifierScore{Said: v[0], Estimated: v[1], N: int(v[2]), Judged: map[string]int{}}
		if x := right[k]; x[1] > 0 {
			s.Truly = float64(x[0]) / float64(x[1])
		}
		for _, j := range c.Judgments() {
			if j.Feed+"/"+j.Sensor != k {
				continue
			}
			s.Judged[j.By]++
			if ok, known := truth[j.ID]; known {
				switch {
				case ok && j.Right < 0.5:
					s.Blamed++
				case !ok && j.Right >= 0.5:
					s.Credited++
				}
			}
		}
		o.Classifiers[k] = s
	}
	r.streams(o, e)
	return o
}

// streams compares who reports with what the radar saw of the entity that the
// reports went to.
func (r *Recording) streams(o *Checks, e *fusion.Engine) {
	owner := r.Owner()
	for x := range e.Graph.Entities {
		if x.Stream == nil {
			continue
		}
		c := map[string]int{}
		for _, n := range x.Nodes {
			if n.Piece == nil {
				continue
			}
			for _, h := range n.Piece.Hits {
				c[owner[h.ID]]++
			}
		}
		if len(c) == 0 {
			continue
		}
		best := ""
		for k, v := range c {
			if best == "" || v > c[best] || v == c[best] && k < best {
				best = k
			}
		}
		o.Streams.All++
		if owner[x.Stream.First] == best {
			o.Streams.Right++
		}
	}
	o.Streams.Given = o.Streams.All
}
