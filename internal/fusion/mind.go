package fusion

import (
	"cmp"
	"slices"
)

// A tracker that changes its mind moves detections between tracks after it
// published them (see Cutter). The pieces that lose detections are finished
// again in the next round like any other that changed; this is what is left to
// do in the graph.

// drop takes a piece that lost all its detections out of the graph.
func (e *Engine) drop(p *Piece) {
	delete(e.changed, p)
	n := e.nodes[p]
	if n == nil {
		return
	}
	delete(e.nodes, p)
	if e.lastOf[p.Track] == n {
		delete(e.lastOf, p.Track)
	}
	if q := e.nodes[p.next]; q != nil && q.hint == n {
		q.hint = nil
	}
	e.Graph.remove(n)
	e.IDs.Gone(n.ID, p.heir())
}

// dropEmpty drops the pieces that have no detections left, and gives the others.
func (e *Engine) dropEmpty(pieces []*Piece) []*Piece {
	return slices.DeleteFunc(pieces, func(p *Piece) bool {
		if len(p.Hits) > 0 {
			return false
		}
		e.drop(p)
		return true
	})
}

// remove takes a node out of the graph: out of its entity, its links and the
// streams that it fits. What was attached to it is lost.
func (g *Graph) remove(n *Node) {
	if e := n.ent; e != nil {
		e.Nodes = slices.DeleteFunc(e.Nodes, func(x *Node) bool { return x == n })
		e.touch()
		if len(e.Nodes) == 0 && e.Stream == nil {
			delete(g.Entities, e)
		}
	}
	for _, p := range n.preds {
		p.from.succs = slices.DeleteFunc(p.from.succs, func(x *Node) bool { return x == n })
	}
	for _, x := range n.succs {
		x.preds = slices.DeleteFunc(x.preds, func(p edge) bool { return p.from == n })
		if x.hint == n {
			x.hint = nil
		}
		x.ent.touch()
	}
	for _, s := range n.streams {
		s.fitting = slices.DeleteFunc(s.fitting, func(x *Node) bool { return x == n })
		s.ent.touch()
	}
	n.preds, n.succs, n.streams, n.fits, n.ent = nil, nil, nil, nil, nil
	g.Nodes = slices.DeleteFunc(g.Nodes, func(x *Node) bool { return x == n })
}

// moved brings the node of a piece up to date with what the tracker moved: its
// entity keeps its nodes in order of time.
func (n *Node) moved() {
	p := n.Piece
	if p == nil || !p.moved || n.ent == nil {
		return
	}
	p.moved = false
	by := func(a, b *Node) int { return cmp.Compare(a.A.T, b.A.T) }
	if e := n.ent; !slices.IsSortedFunc(e.Nodes, by) {
		slices.SortStableFunc(e.Nodes, by)
	}
}

// Entity is the one that a node is part of now, or nil if it was taken out.
func (n *Node) Entity() *Entity { return n.ent }

// Minds is how often the tracker changed its mind so far.
func (e *Engine) Minds() Minds { return e.cutter.Mind }
