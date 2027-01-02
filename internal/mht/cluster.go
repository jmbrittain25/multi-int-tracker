package mht

import (
	"container/heap"
	"slices"
	"strconv"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
)

// merge makes one cluster of several: every pair of their hypotheses, of which
// the best are kept. The first keeps its place and id.
func (tr *Tracker) merge(cs []*cluster) *cluster {
	slices.SortFunc(cs, func(a, b *cluster) int { return a.id - b.id })
	c := cs[0]
	for _, o := range cs[1:] {
		off := len(c.trees)
		c.trees = append(c.trees, o.trees...)
		c.hyps = tr.product(c.hyps, o.hyps, off)
		c.scans = mergeParts(c.scans, o.scans)
		o.dead = true
	}
	return c
}

// product gives the best pairs of two lists of hypotheses, best first.
func (tr *Tracker) product(a, b []*hyp, off int) []*hyp {
	if len(a) == 0 || len(b) == 0 {
		return append(a, b...)
	}
	q := &pairs{a: a, b: b}
	heap.Push(q, [2]int{0, 0})
	seen := map[[2]int]bool{{0, 0}: true}
	var o []*hyp
	for q.Len() > 0 && len(o) < tr.cfg.Hypotheses {
		p := heap.Pop(q).([2]int)
		s := a[p[0]].score + b[p[1]].score
		if len(o) > 0 && s < o[0].score-tr.prune {
			break
		}
		h := &hyp{score: s, leaves: make([]*node, off, off+len(b[p[1]].leaves))}
		copy(h.leaves, a[p[0]].leaves)
		h.leaves = append(h.leaves, b[p[1]].leaves...)
		o = append(o, h)
		for _, n := range [2][2]int{{p[0] + 1, p[1]}, {p[0], p[1] + 1}} {
			if n[0] < len(a) && n[1] < len(b) && !seen[n] {
				seen[n] = true
				heap.Push(q, n)
			}
		}
	}
	return o
}

type pairs struct {
	a, b []*hyp
	q    [][2]int
}

func (p *pairs) Len() int { return len(p.q) }
func (p *pairs) Less(i, j int) bool {
	x, y := p.q[i], p.q[j]
	sx, sy := p.a[x[0]].score+p.b[x[1]].score, p.a[y[0]].score+p.b[y[1]].score
	if sx != sy {
		return sx > sy
	}
	return x[0] < y[0] || x[0] == y[0] && x[1] < y[1]
}
func (p *pairs) Swap(i, j int) { p.q[i], p.q[j] = p.q[j], p.q[i] }
func (p *pairs) Push(x any)    { p.q = append(p.q, x.([2]int)) }
func (p *pairs) Pop() any {
	x := p.q[len(p.q)-1]
	p.q = p.q[:len(p.q)-1]
	return x
}

func mergeParts(a, b []*part) []*part {
	o := make([]*part, 0, len(a)+len(b))
	i, j := 0, 0
	for i < len(a) || j < len(b) {
		switch {
		case j == len(b) || i < len(a) && a[i].seq < b[j].seq:
			o = append(o, a[i])
			i++
		case i == len(a) || b[j].seq < a[i].seq:
			o = append(o, b[j])
			j++
		default: // one look in both
			o = append(o, &part{seq: a[i].seq, t: a[i].t, dets: append(slices.Clone(a[i].dets), b[j].dets...)})
			i++
			j++
		}
	}
	return o
}

// owners maps each detection that is not final to the tree that a hypothesis
// gives it to.
func owners(h *hyp) map[*det]int {
	o := map[*det]int{}
	for i, l := range h.leaves {
		if l != nil {
			l.undecided(func(x *det) { o[x] = i })
		}
	}
	return o
}

// decide makes final what the best hypothesis says of the oldest k scans of a
// cluster, and drops the hypotheses that say otherwise (N-scan pruning).
func (tr *Tracker) decide(c *cluster, k int) {
	k = min(k, len(c.scans))
	if k == 0 || len(c.hyps) == 0 {
		return
	}
	best := c.hyps[0]
	mine := owners(best)
	keep := c.hyps[:1]
	for _, h := range c.hyps[1:] {
		theirs := owners(h)
		same := true
		for _, p := range c.scans[:k] {
			for _, x := range p.dets {
				a, ok := mine[x]
				b, ok2 := theirs[x]
				if a != b || ok != ok2 {
					same = false
				}
			}
		}
		if same {
			keep = append(keep, h)
		}
	}
	c.hyps = keep
	deciding := map[*det]bool{}
	for _, p := range c.scans[:k] {
		for _, x := range p.dets {
			deciding[x] = true
		}
	}
	// What the best hypothesis gives to its trees is theirs for good: a point
	// that named it need not say it again, and one that did not owes it.
	for i, l := range best.leaves {
		if l == nil {
			continue
		}
		o := &c.trees[i].out
		l.undecided(func(x *det) {
			if !deciding[x] {
				return
			}
			if o.named[x] {
				delete(o.named, x)
			} else {
				o.owed = append(o.owed, x)
			}
		})
	}
	for x := range deciding {
		x.decided = true
	}
	if tr.clutter != nil {
		// What the best hypothesis gives to no confirmed track was a false alarm.
		for _, p := range c.scans[:k] {
			for _, x := range p.dets {
				i, ok := mine[x]
				if !x.ghost && (!ok || !best.leaves[i].confirmed) {
					tr.clutter.falseAlarm(x.d.Mode, tr.now)
				}
			}
		}
	}
	// The past before what is final is no longer needed.
	for _, h := range c.hyps {
		for _, l := range h.leaves {
			if l == nil {
				continue
			}
			for n := l.hit(); n != nil; n = n.parent {
				if n.det.decided {
					n.parent = nil
					break
				}
			}
		}
	}
	c.scans = slices.Delete(c.scans, 0, k)
}

// settle removes trees that no hypothesis holds, and splits a cluster into
// those parts that compete for no detection that is not final. It gives the
// clusters that result.
func (tr *Tracker) settle(c *cluster) []*cluster {
	used := make([]bool, len(c.trees))
	for _, h := range c.hyps {
		for i, l := range h.leaves {
			used[i] = used[i] || l != nil
		}
	}
	if slices.Contains(used, false) {
		var trees []*tree
		for i, t := range c.trees {
			if used[i] {
				trees = append(trees, t)
			} else {
				tr.hide(t, true)
			}
		}
		for _, h := range c.hyps {
			var leaves []*node
			for i := range c.trees {
				if used[i] {
					leaves = append(leaves, h.leaf(i))
				}
			}
			h.leaves = leaves
		}
		c.trees = trees
	}
	if len(c.trees) == 0 {
		if tr.clutter != nil { // all that is left was false
			for _, p := range c.scans {
				for _, x := range p.dets {
					if !x.decided && !x.ghost {
						tr.clutter.falseAlarm(x.d.Mode, tr.now)
					}
				}
			}
		}
		c.dead = true
		return nil
	}
	// Trees that may hold the same detection belong together.
	parent := make([]int, len(c.trees))
	for i := range parent {
		parent[i] = i
	}
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	holder := map[*det]int{}
	for _, h := range c.hyps {
		for i, l := range h.leaves {
			if l == nil {
				continue
			}
			l.undecided(func(x *det) {
				if j, ok := holder[x]; ok {
					a, b := find(i), find(j)
					if a != b {
						parent[max(a, b)] = min(a, b)
					}
				} else {
					holder[x] = i
				}
			})
		}
	}
	// What no hypothesis gives to a track is a false alarm in all of them.
	for _, p := range c.scans {
		p.dets = slices.DeleteFunc(p.dets, func(x *det) bool {
			_, ok := holder[x]
			if !ok && !x.decided && !x.ghost && tr.clutter != nil {
				tr.clutter.falseAlarm(x.d.Mode, tr.now)
			}
			x.decided = x.decided || !ok
			return !ok
		})
	}
	c.scans = slices.DeleteFunc(c.scans, func(p *part) bool { return len(p.dets) == 0 })
	var roots []int
	for i := range c.trees {
		if find(i) == i {
			roots = append(roots, i)
		}
	}
	tr.Stats.Largest = max(tr.Stats.Largest, len(c.trees))
	if len(roots) == 1 {
		tr.Stats.Hypotheses[min(len(c.hyps), len(tr.Stats.Hypotheses)-1)]++
		return []*cluster{c}
	}
	var out []*cluster
	all, hyps0, scans0 := c.trees, c.hyps, c.scans
	for k, r := range roots {
		n := c
		if k > 0 {
			n = &cluster{id: tr.nextID}
			tr.nextID++
			tr.clusters = append(tr.clusters, n)
		}
		var members []int
		for i := range all {
			if find(i) == r {
				members = append(members, i)
			}
		}
		var hyps []*hyp
		have := map[string]int{}
		for _, h := range hyps0 {
			p := &hyp{leaves: make([]*node, len(members))}
			var key strings.Builder
			for j, i := range members {
				p.leaves[j] = h.leaf(i)
				if l := p.leaves[j]; l != nil {
					key.WriteString(strconv.Itoa(l.id))
				}
				key.WriteByte(',')
			}
			if _, dup := have[key.String()]; dup {
				continue
			}
			have[key.String()] = len(hyps)
			p.rescore()
			hyps = append(hyps, p)
		}
		hyps = tr.keep(hyps)
		var scans []*part
		for _, p := range scans0 {
			q := &part{seq: p.seq, t: p.t}
			for _, x := range p.dets {
				if find(holder[x]) == r {
					q.dets = append(q.dets, x)
				}
			}
			if len(q.dets) > 0 {
				scans = append(scans, q)
			}
		}
		trees := make([]*tree, len(members))
		for j, i := range members {
			trees[j] = all[i]
		}
		n.trees, n.hyps, n.scans = trees, hyps, scans
		tr.Stats.Hypotheses[min(len(hyps), len(tr.Stats.Hypotheses)-1)]++
		out = append(out, n)
	}
	return out
}

// age ends what was not seen for too long, in every hypothesis. A tentative
// track that ends was a false one, and leaves the hypotheses. A confirmed one
// keeps its score, as a thing that went away, until no hypothesis holds it
// otherwise. It says whether anything changed.
func (tr *Tracker) age(c *cluster) bool {
	end := map[*node]bool{}
	changed := false
	for _, h := range c.hyps {
		for i, l := range h.leaves {
			if l == nil || l.ended {
				continue
			}
			gone, ok := end[l]
			if !ok {
				gone = tr.over(l)
				end[l] = gone
			}
			if !gone {
				continue
			}
			changed = true
			if !l.confirmed {
				h.leaves[i] = nil
				continue
			}
			if l.end == nil {
				n := tr.node(l.tree, l.hit(), nil)
				n.est, n.feat, n.hits, n.last, n.confirmed = l.est, l.feat, l.hits, l.last, true
				n.llr, n.support, n.ended = l.llr, l.support, true
				n.summarise()
				l.end = n
			}
			if h == c.hyps[0] {
				tr.drop(c.trees[i], l)
			}
			h.leaves[i] = l.end
		}
	}
	// Trees that ended in every hypothesis, with nothing that is not final, are
	// forgotten.
	for i := range c.trees {
		over := true
		for _, h := range c.hyps {
			if l := h.leaf(i); l != nil {
				l.undecided(func(*det) { over = false })
				over = over && l.ended
			}
		}
		if over {
			for _, h := range c.hyps {
				if i < len(h.leaves) && h.leaves[i] != nil {
					h.leaves[i] = nil
					changed = true
				}
			}
		}
	}
	if !changed {
		return false
	}
	// Hypotheses that now say the same are one.
	have := map[string]bool{}
	keep := c.hyps[:0]
	for _, h := range c.hyps {
		var key strings.Builder
		for _, l := range h.leaves {
			if l != nil {
				key.WriteString(strconv.Itoa(l.id))
			}
			key.WriteByte(',')
		}
		if have[key.String()] {
			continue
		}
		have[key.String()] = true
		h.rescore()
		keep = append(keep, h)
	}
	c.hyps = tr.keep(keep)
	return true
}

// keep orders hypotheses, best first, and keeps those that are likely enough.
func (tr *Tracker) keep(hyps []*hyp) []*hyp {
	slices.SortStableFunc(hyps, func(a, b *hyp) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		}
		return 0
	})
	n := 1
	for n < len(hyps) && n < tr.cfg.Hypotheses && hyps[n].score >= hyps[0].score-tr.prune {
		n++
	}
	clear(hyps[n:])
	return hyps[:n]
}

// over says whether a leaf has been without news for too long, as the basic
// tracker decides: by time, or because it is too uncertain.
func (tr *Tracker) over(l *node) bool {
	idle := tr.now - l.last
	life := feedtracker.LifeOf(l.kind)
	if !l.confirmed {
		return idle > life.Tentative
	}
	if idle > life.Coast {
		return true
	}
	if idle < 60 {
		return false
	}
	e := l.est
	e.Predict(tr.now)
	return e.Spread() > life.MaxSigma
}
