package fusion

import (
	"math"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// What the engine does with what the checker has learned: the word of a source
// weighs as far as it is believed.

const (
	doubtedAt    = 0.9 // probability that its places are false at which a stream matches nothing
	trustedAgain = 0.5 // and below which it matches again
)

// weigh runs the checks and applies what changed. It returns what has to be
// thought over again.
func (e *Engine) weigh() (nodes []*Node, streams []*Stream) {
	g := e.Graph
	kind, merges := e.check.Run(e.now)
	for _, m := range merges {
		from, to := m[0], m[1]
		nodes = append(nodes, g.merge(from, to)...)
		if a := g.Streams[to]; a != nil {
			streams = append(streams, a)
		}
		if r, ok := e.reports[from]; ok {
			e.reports[to] = append(e.reports[to], r...)
			delete(e.reports, from)
		}
	}
	for _, k := range kind {
		if s := g.Streams[k]; s != nil && s.last != nil {
			s.said = reportEvidence(s.last, e.check.doubt(k, onClass))
			s.Ev = sum(s.said, s.heard)
			s.self = logSum(s.Ev, g.prior)
			s.ent.touch()
			streams = append(streams, s)
		}
	}
	for _, k := range e.check.suspected() {
		s := g.Streams[k]
		if s == nil {
			continue
		}
		switch p := e.check.doubt(k, onPosition); {
		case !s.doubted && p > doubtedAt:
			nodes = append(nodes, g.doubt(s)...)
			streams = append(streams, s)
		case s.doubted && p < trustedAgain:
			s.doubted = false
			streams = append(streams, s)
		}
	}
	return nodes, streams
}

// suspected lists the streams whose places are doubted at all, or were.
func (c *Checker) suspected() []string {
	seen := map[string]bool{}
	var o []string
	for _, k := range sortedKeys(c.sources) {
		s := c.sources[k]
		if s.feed == feed.SelfReports && s.b[onPosition].L > -1 {
			if key := c.stream(s.name); !seen[key] {
				seen[key] = true
				o = append(o, key)
			}
		}
	}
	slices.Sort(o)
	return o
}

// weighReport takes out of a report the offset of who passed it on, and makes a
// doubted place less sure.
func (c *Checker) weighReport(stream string, r *feed.Report, k *Kin) {
	if de, dn, ok := c.shiftOf(feed.SelfReports, r.Sensor); ok {
		k.Lon, k.Lat = geo.Step(k.Lon, k.Lat, -de, -dn)
	}
	if p := c.doubt(stream, onPosition); p > 0.5 {
		s := 1000 * p * p
		k.P[0][0] += s * s
		k.P[1][1] += s * s
	}
}

// temper makes probabilities less sure by the power k, what they leave over
// counting as one more.
func temper(g []feed.Guess, k float64) []feed.Guess {
	o := slices.Clone(g)
	rest := 1.0
	for _, x := range g {
		rest -= x.Prob
	}
	total := 0.0
	if rest > 1e-3 {
		total = math.Pow(rest, k)
	}
	for i := range o {
		o[i].Prob = math.Pow(max(o[i].Prob, 0), k)
		total += o[i].Prob
	}
	for i := range o {
		o[i].Prob /= total
	}
	return o
}

// classified corrects the word of the classifier by what was learned of its
// sensor, and says what share of the time it means nothing.
func (c *Checker) classified(x *feed.Classified) (*feed.Classified, float64) {
	o := *x
	if de, dn, ok := c.shiftOf(feed.Classification, x.Sensor); ok {
		o.Position.Lon, o.Position.Lat = geo.Step(o.Position.Lon, o.Position.Lat, -de, -dn)
	}
	q := c.classifiers[feed.Classification+"/"+x.Sensor]
	switch {
	case q == nil || q.N < 20:
		return &o, 0.1
	case q.overconfident():
		o.Classes = temper(o.Classes, q.temper())
		return &o, 0.1
	}
	return &o, 0.1 + 0.85*max(0, 1-q.trust()-0.05)
}

// heard does the same for an interception, and gives how much its word on the
// emitter weighs.
func (c *Checker) heard(x *feed.Signal) (*feed.Signal, float64) {
	o := *x
	if de, dn, ok := c.shiftOf(feed.Signals, x.Sensor); ok {
		move := func(p [2]float64) [2]float64 {
			lon, lat := geo.Step(p[0], p[1], -de, -dn)
			return [2]float64{lon, lat}
		}
		if o.Position != nil {
			p := *o.Position
			m := move([2]float64{p.Lon, p.Lat})
			p.Lon, p.Lat = m[0], m[1]
			o.Position = &p
		}
		o.Region = slices.Clone(o.Region)
		for i := range o.Region {
			o.Region[i] = move(o.Region[i])
		}
		if o.Bearing != nil {
			b := *o.Bearing
			b.Line = slices.Clone(b.Line)
			for i := range b.Line {
				b.Line[i] = move(b.Line[i])
			}
			o.Bearing = &b
		}
	}
	q := c.classifiers[feed.Signals+"/"+x.Sensor]
	if q == nil || q.N < 20 {
		return &o, 1
	}
	if q.overconfident() {
		o.Emitters = temper(o.Emitters, q.temper())
	}
	return &o, clamp(q.trust(), 0.1, 1)
}

// note keeps with each source the entity that it is part of.
func (c *Checker) note(g *Graph) {
	for _, k := range sortedKeys(g.Streams) {
		s := g.Streams[k]
		if s.ent == nil {
			continue
		}
		for _, name := range append([]string{k}, c.into[k]...) {
			if x := c.sources[feed.SelfReports+"/"+name]; x != nil {
				x.entity = s.ent.ID
			}
		}
	}
}

// doubt takes a stream whose places are not believed out of every match, and
// returns the nodes that must find their place again.
func (g *Graph) doubt(s *Stream) (freed []*Node) {
	s.doubted = true
	g.unfit(s)
	if old := s.ent; old != nil && len(old.Nodes) > 0 {
		old.Stream = nil
		old.touch()
		g.alone(nil, s)
		freed = old.Nodes
	}
	return freed
}

// unfit removes a stream from the nodes that it was matched with.
func (g *Graph) unfit(s *Stream) {
	for _, n := range s.fitting {
		n.streams = slices.DeleteFunc(n.streams, func(x *Stream) bool { return x == s })
	}
	s.fitting, s.counts = nil, nil
}

// merge holds that what stream from reported is what stream to did: one thing
// under two addresses. It returns the nodes that must find their place again.
func (g *Graph) merge(from, to string) (freed []*Node) {
	b := g.Streams[from]
	if b == nil || strings.EqualFold(from, to) {
		return nil
	}
	g.unfit(b)
	old := b.ent
	if old != nil && old.Stream == b {
		old.Stream = nil
		old.touch()
		if len(old.Nodes) == 0 {
			delete(g.Entities, old)
		} else {
			freed = old.Nodes
		}
	}
	delete(g.Streams, from)
	for _, n := range g.Nodes {
		delete(n.fits, b)
	}
	var said Evidence
	if g.Streams[to] == nil {
		said = b.said
	}
	a := g.Report(to, b.First, b.Dom, b.Reports, said)
	a.Prints = append(a.Prints, b.Prints...)
	a.Loose = append(a.Loose, b.Loose...)
	if b.last != nil && (a.last == nil || b.last.Collected.After(a.last.Collected)) {
		a.last = b.last
	}
	b.ent = a.ent // so that the record of the old entity says where it went
	return freed
}
