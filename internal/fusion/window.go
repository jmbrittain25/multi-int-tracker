package fusion

import (
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// The sliding window keeps the working set bounded. An entity that has not been
// seen for its horizon can no longer be joined by place and motion; once data
// that comes late (Window.Late) can no longer reach it either, it is written
// once more as dormant and leaves the working set: its nodes, pieces, hits and
// profiles. Of an entity that reports itself a compact summary stays, so that
// it comes back under its own ID when its address is heard again.

// Summary is what is kept of a dormant entity that reported itself.
type Summary struct {
	ID      string    // of the entity
	Version int       // of its last record
	Last    float64   // when it was last seen
	Dom     wire.Kind // of the stream
	Heard   Evidence  // what signals said of it, if anything
	Prints  []Print
}

// Dormant lists the entities that left the working set in the last round. They
// are not in Entities any more, but whole.
func (g *Graph) Dormant() []*Entity { return g.sleepy }

// HorizonOf is how long an entity may go unseen and still be joined.
func (g *Graph) HorizonOf(x *Entity) float64 {
	if k := len(x.Nodes); k > 0 && x.Nodes[k-1].set.Level != "" {
		return x.Nodes[k-1].set.Horizon
	}
	return g.Settings.For(x.Domain(), nil).Horizon
}

// Asleep is the summary of each dormant address, by stream.
func (g *Graph) Asleep() map[string]*Summary { return g.asleep }

// Archive keeps what leaves the working set at hand, for measuring only.
// Restore puts it back when the replay is over.
func (g *Graph) Archive() { g.archive = &archive{} }

type archive struct {
	entities []*Entity
	nodes    []*Node
}

// Restore puts back all that left the working set, so that a measurement sees
// every entity there was. Matching must not go on after it.
func (g *Graph) Restore() {
	if g.archive == nil {
		return
	}
	for _, e := range g.archive.entities {
		g.Entities[e] = true
	}
	g.Nodes = append(g.archive.nodes, g.Nodes...)
	g.archive = &archive{}
}

// Kept counts what is in the working set now: nodes, entities and streams.
func (g *Graph) Kept() (nodes, entities, streams int) {
	return len(g.Nodes), len(g.Entities), len(g.Streams)
}

// slide takes out of the working set what can not be reached any more.
func (e *Engine) slide() {
	g := e.Graph
	w := g.Settings.Window
	var out []*Entity
	for _, x := range g.sorted() {
		_, to := x.Span()
		if e.now-to > g.HorizonOf(x)+float64(w.Late) {
			out = append(out, x)
		}
	}
	if len(out) == 0 {
		return
	}
	gone := map[*Node]bool{}
	ents := map[*Entity]bool{}
	for _, x := range out {
		ents[x] = true
		for _, n := range x.Nodes {
			gone[n] = true
		}
	}
	if e.tuner != nil {
		for _, x := range out {
			e.tuner.teach(g, x, e.now, true)
		}
	}
	g.Nodes = slices.DeleteFunc(g.Nodes, func(n *Node) bool { return gone[n] })
	for _, n := range g.Nodes {
		n.preds = slices.DeleteFunc(n.preds, func(p edge) bool { return gone[p.from] })
		n.succs = slices.DeleteFunc(n.succs, func(x *Node) bool { return gone[x] })
		if gone[n.hint] {
			n.hint = nil
		}
		for k := range n.counts {
			if gone[k] {
				delete(n.counts, k)
			}
		}
		for s := range n.fits {
			if s.ent != nil && ents[s.ent] {
				delete(n.fits, s)
			}
		}
		n.streams = slices.DeleteFunc(n.streams, func(s *Stream) bool { return ents[s.ent] })
	}
	for _, s := range g.Streams {
		s.fitting = slices.DeleteFunc(s.fitting, func(n *Node) bool { return gone[n] })
		for k := range s.counts {
			if ents[k] {
				delete(s.counts, k)
			}
		}
	}
	for _, x := range out {
		delete(g.Entities, x)
		version := g.told[x].version
		delete(g.told, x) // not gone into another: what is told of it stays as it was
		g.sleepy = append(g.sleepy, x)
		if s := x.Stream; s != nil {
			delete(g.Streams, s.ID)
			if x.set().ByAddress {
				_, to := x.Span()
				g.asleep[s.ID] = &Summary{ID: x.ID, Version: version, Last: to, Dom: s.Dom, Heard: s.heard, Prints: s.Prints}
			}
		}
		for _, n := range x.Nodes {
			p := n.Piece
			if p == nil {
				continue
			}
			delete(e.nodes, p)
			if e.lastOf[p.Track] == n {
				delete(e.lastOf, p.Track)
			}
			if e.cutter.open[p.Track] == p {
				delete(e.cutter.open, p.Track) // a hit that still comes starts a piece of its own
			}
			delete(e.changed, p)
		}
		if g.archive != nil {
			g.archive.entities = append(g.archive.entities, x)
			g.archive.nodes = append(g.archive.nodes, x.Nodes...)
		}
	}
	e.slept += len(out)
}

// set is what applies to an entity, by its newest node.
func (x *Entity) set() Effective {
	if k := len(x.Nodes); k > 0 {
		return x.Nodes[k-1].set
	}
	return Effective{ByAddress: true}
}

// wake brings back a dormant address, with the ID that its entity had. The
// stream is new, under the same key.
func (g *Graph) wake(s *Stream) {
	sm := g.asleep[s.ID]
	if sm == nil {
		return
	}
	delete(g.asleep, s.ID)
	e := s.ent
	e.ID = sm.ID
	g.told[e] = told{version: sm.Version}
	if sm.Heard != nil {
		s.heard = sm.Heard
		s.Ev = sum(s.said, s.heard)
	}
	s.Prints = sm.Prints
	g.woken++
}

// Levels counts the entities in the working set by the level of their settings.
func (g *Graph) Levels() map[string]int {
	o := map[string]int{}
	for e := range g.Entities {
		if k := len(e.Nodes); k > 0 {
			o[e.Nodes[k-1].set.Level]++
		}
	}
	return o
}

// HorizonOf is how long an entity may go unseen and still be joined, for the
// ID registry: an open ID whose entity is unseen longer is dormant.
func (e *Engine) HorizonOf(x *Entity) float64 { return e.Graph.HorizonOf(x) }
