package mht

import (
	"math"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// option is a detection that a leaf could take.
type option struct {
	row  int
	gain float64 // log likelihood ratio against a false alarm
	est  feedtracker.Estimate
}

// work is what one look means for one leaf.
type work struct {
	n    *node
	miss float64 // log of the chance that the look missed it, 0 if it did not look
	opts []option
}

// process takes one look: every leaf near it may take a detection or miss it,
// and every detection may start a tree.
func (tr *Tracker) process(s *scan) {
	tr.seq++
	s.seq = tr.seq
	tr.Stats.Scans++
	if tr.clutter != nil {
		tr.clutter.look(s.mode, tr.now)
	}
	slices.SortFunc(s.dets, func(a, b *det) int { return strings.Compare(a.d.ID, b.d.ID) })
	box := [4]float64{180, 90, -180, -90}
	reach := 0.0
	for _, x := range s.dets {
		x.obs = feedtracker.Observe(x.d)
		x.t, x.seq = x.obs.T(), s.seq
		var sigma float64
		x.lon, x.lat, sigma = x.obs.Place()
		x.fa = tr.falseDensity(s.mode, x.obs)
		if tr.clutter != nil && tr.clutter.cells != nil {
			x.fa += tr.clutter.local(s.mode, x.lon, x.lat, tr.now)
			tr.clutter.seen(s.mode, x.lon, x.lat, tr.now)
		}
		x.newGain = feedtracker.Background(x.obs, tr.first, tr.now) - x.fa
		if tr.cfg.Noise != nil {
			x.noise = tr.cfg.Noise(x.d)
			x.newGain += x.noise
		}
		box = [4]float64{min(box[0], x.lon), min(box[1], x.lat), max(box[2], x.lon), max(box[3], x.lat)}
		reach = max(reach, 5*sigma)
	}
	if s.mode == "air" {
		reach += 1000
	}
	// The leaves near the look, cluster by cluster, and the aircraft whose echo
	// a surface search may see.
	type touched struct {
		c     *cluster
		works []*work
		hits  bool
	}
	var near []*touched
	var air []*node
	for _, c := range tr.clusters {
		if c.dead {
			continue
		}
		var t *touched
		for _, h := range c.hyps {
			for _, l := range h.leaves {
				if l == nil || l.ended || l.checked == s.seq {
					continue
				}
				l.checked = s.seq
				if !l.near(box, s.t, max(reach, 3*view)) {
					continue
				}
				if s.mode != "air" && l.kind == wire.Air && l.confirmed && h == c.hyps[0] && l.near(box, s.t, 15e3) {
					air = append(air, l)
				}
				w := tr.consider(s, l, reach)
				if w.miss == 0 && len(w.opts) == 0 {
					continue
				}
				if t == nil {
					t = &touched{c: c}
					near = append(near, t)
				}
				t.works = append(t.works, w)
				t.hits = t.hits || len(w.opts) > 0
			}
		}
	}
	for _, x := range s.dets {
		for _, l := range air {
			if x.ghost = feedtracker.Ghost(x.d, &l.est); x.ghost {
				break
			}
		}
	}
	// Detections and clusters that meet form groups, which are taken apart.
	n := len(s.dets)
	parent := make([]int, n+len(near))
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	union := func(a, b int) {
		a, b = find(a), find(b)
		if a < b {
			a, b = b, a
		}
		parent[a] = b
	}
	for k, t := range near {
		for _, w := range t.works {
			for _, o := range w.opts {
				union(o.row, n+k)
			}
		}
	}
	type group struct {
		rows     []int
		clusters []int
	}
	groups := map[int]*group{}
	var roots []int
	for i := range parent {
		r := find(i)
		g := groups[r]
		if g == nil {
			g = &group{}
			groups[r] = g
			roots = append(roots, r)
		}
		if i < n {
			g.rows = append(g.rows, i)
		} else {
			g.clusters = append(g.clusters, i-n)
		}
	}
	for _, r := range roots {
		g := groups[r]
		if len(g.clusters) == 0 {
			for _, row := range g.rows {
				tr.start(s, s.dets[row])
			}
			continue
		}
		var cs []*cluster
		var works []*work
		for _, k := range g.clusters {
			cs = append(cs, near[k].c)
			works = append(works, near[k].works...)
		}
		c := tr.merge(cs)
		tr.expand(c, s, g.rows, works)
		for _, c := range tr.settle(c) {
			tr.report(c)
		}
	}
}

// consider works out what a look means for a leaf.
func (tr *Tracker) consider(s *scan, l *node, reach float64) *work {
	w := &work{n: l}
	e := l.est
	e.Predict(s.t)
	lon, lat, sigma := e.Place()
	dist := math.Inf(1)
	for row, x := range s.dets {
		de, dn := geo.Offset(lon, lat, x.lon, x.lat)
		d := math.Hypot(de, dn)
		dist = min(dist, d)
		if d > reach+5*sigma {
			continue
		}
		f := l.est
		d2, logL, far := f.Update(x.obs)
		if far || d2 > x.obs.Gate() {
			continue
		}
		gain := logL + math.Log(pd[s.mode]) - x.fa
		if tr.cfg.Noise != nil {
			gain += x.noise
		}
		if tr.cfg.Scorer != nil || l.feat != nil {
			course, wide, _ := f.Course()
			if tr.cfg.Scorer != nil {
				gain += tr.cfg.Scorer(l.tree.id, x.d, course, wide)
			}
			if l.feat != nil {
				gain += l.feat.Compare(x.d, course, wide)
			}
		}
		w.opts = append(w.opts, option{row, gain, f})
	}
	if p := seen(s, &e, l.kind, dist) * max(tr.cfg.Misses, 0); p > 0 {
		w.miss = math.Log1p(-min(p, 0.99))
	}
	return w
}

// start makes a cluster of a detection that no tree could take.
func (tr *Tracker) start(s *scan, x *det) {
	if x.ghost {
		x.decided = true
		return
	}
	c := &cluster{id: tr.nextID}
	tr.nextID++
	root := tr.root(c, x)
	c.hyps = []*hyp{{score: root.llr, leaves: []*node{root}}}
	c.scans = []*part{{seq: s.seq, t: s.t, dets: []*det{x}}}
	tr.clusters = append(tr.clusters, c)
	tr.report(c)
}

// root starts a tree in a cluster.
func (tr *Tracker) root(c *cluster, x *det) *node {
	t := &tree{id: treeID(x.d), born: x.t}
	c.trees = append(c.trees, t)
	tr.Stats.Trees++
	n := tr.node(t, nil, x)
	n.est = feedtracker.Begin(x.obs)
	n.llr, n.hits, n.last = x.newGain, 1, x.t
	n.summarise()
	if tr.cfg.Features != nil {
		n.feat = tr.cfg.Features.New()
		n.feat.Take(x.d, 0, 9)
	}
	tr.confirm(n)
	return n
}

func (tr *Tracker) node(t *tree, parent *node, x *det) *node {
	tr.Stats.nodes++
	return &node{id: tr.Stats.nodes, tree: t, parent: parent, det: x}
}

func (tr *Tracker) confirm(n *node) {
	n.confirmed = n.confirmed || n.hits >= tr.cfg.Hits && n.support >= tr.cfg.Confirm && n.llr >= tr.cfg.Confirm
}

// kidOf gives the leaf that a leaf becomes when it takes a detection, or
// misses the look if x is nil. Hypotheses that agree share it.
func (tr *Tracker) kidOf(l *node, x *det, o *option, miss float64) *node {
	if l.made != tr.seq {
		l.made, l.kids = tr.seq, l.kids[:0]
	}
	for _, k := range l.kids {
		if k.det == x {
			return k.n
		}
	}
	n := tr.node(l.tree, l.hit(), x)
	n.est, n.feat, n.hits, n.last, n.confirmed = l.est, l.feat, l.hits, l.last, l.confirmed
	if x == nil {
		n.llr, n.support = l.llr+miss, l.support+miss
	} else {
		n.est = o.est
		n.llr, n.support = l.llr+o.gain, l.support+o.gain-x.newGain
		n.hits++
		n.last = max(l.last, x.t)
		if l.feat != nil {
			course, wide, _ := n.est.Course()
			n.feat = l.feat.(Branching).Clone()
			n.feat.Take(x.d, course, wide)
		}
		tr.confirm(n)
	}
	n.summarise()
	l.kids = append(l.kids, kid{x, n})
	return n
}

// expand gives each hypothesis of a cluster its best children for a look, and
// keeps the best of them all. rows are the detections of the look for the
// cluster; works say what each leaf near the look could do.
func (tr *Tracker) expand(c *cluster, s *scan, rows []int, works []*work) {
	byLeaf := map[*node]*work{}
	for _, w := range works {
		byLeaf[w.n] = w
	}
	local := map[int]int{}
	for r, row := range rows {
		local[row] = r
	}
	index := map[*tree]int{}
	for i, t := range c.trees {
		index[t] = i
	}
	type gen struct {
		h    *hyp
		base float64
		cols []*node
		k    *kbest
	}
	n := len(rows)
	var gens []*gen
	for _, h := range c.hyps {
		g := &gen{h: h, base: h.score}
		for _, l := range h.leaves {
			if w := byLeaf[l]; l != nil && w != nil {
				g.base += w.miss
				if len(w.opts) > 0 {
					g.cols = append(g.cols, l)
				}
			}
		}
		cost := make([][]float64, n)
		for r := range cost {
			cost[r] = make([]float64, len(g.cols)+n)
			for j := range cost[r] {
				cost[r][j] = never
			}
			if x := s.dets[rows[r]]; x.ghost {
				cost[r][len(g.cols)+r] = 0
			} else {
				cost[r][len(g.cols)+r] = -x.newGain
			}
		}
		for j, l := range g.cols {
			w := byLeaf[l]
			for _, o := range w.opts {
				if r, ok := local[o.row]; ok {
					cost[r][j] = -(o.gain - w.miss)
				}
			}
		}
		g.k = newKbest(cost)
		gens = append(gens, g)
	}
	defer func() {
		tr.Stats.Problems += len(gens)
		for _, g := range gens {
			tr.Stats.Assignments += g.k.solved
		}
	}()
	roots := map[*det]*node{}
	var kids []*hyp
	for len(kids) < tr.cfg.Hypotheses {
		var best *gen
		top := math.Inf(-1)
		for _, g := range gens {
			if total, ok := g.k.peek(); ok && g.base-total > top {
				best, top = g, g.base-total
			}
		}
		if best == nil || len(kids) > 0 && top < kids[0].score-tr.prune {
			break
		}
		sol, _ := best.k.next()
		h := &hyp{leaves: slices.Clone(best.h.leaves)}
		for i, l := range h.leaves {
			if w := byLeaf[l]; l != nil && w != nil && w.miss < 0 {
				h.leaves[i] = tr.kidOf(l, nil, nil, w.miss)
			}
		}
		for r, col := range sol {
			x := s.dets[rows[r]]
			if col < len(best.cols) {
				l := best.cols[col]
				w := byLeaf[l]
				k := slices.IndexFunc(w.opts, func(o option) bool { return o.row == rows[r] })
				h.leaves[index[l.tree]] = tr.kidOf(l, x, &w.opts[k], 0)
				continue
			}
			if x.ghost {
				continue
			}
			root := roots[x]
			if root == nil {
				root = tr.root(c, x)
				roots[x] = root
				index[root.tree] = len(c.trees) - 1
			}
			for len(h.leaves) < len(c.trees) {
				h.leaves = append(h.leaves, nil)
			}
			h.leaves[index[root.tree]] = root
		}
		h.rescore()
		kids = append(kids, h)
	}
	c.hyps = kids
	for _, w := range works { // the children are known to the hypotheses now
		w.n.kids = nil
	}
	if n > 0 {
		p := &part{seq: s.seq, t: s.t}
		for _, row := range rows {
			if x := s.dets[row]; !x.ghost || slices.ContainsFunc(kids, func(h *hyp) bool { return holds(h, x) }) {
				p.dets = append(p.dets, x)
			} else {
				x.decided = true
			}
		}
		if len(p.dets) > 0 {
			c.scans = append(c.scans, p)
		}
	}
	for len(c.scans) > tr.cfg.Depth {
		tr.decide(c, 1)
	}
	if len(c.trees) > tr.cfg.MaxTrees && len(c.scans) > 0 {
		tr.Stats.Decided++
		tr.decide(c, len(c.scans))
	}
}

// holds says whether a hypothesis gives a detection to a track.
func holds(h *hyp, x *det) bool {
	for _, l := range h.leaves {
		if l != nil && (l.det == x || l.det == nil && l.parent != nil && l.parent.det == x) {
			return true
		}
	}
	return false
}
