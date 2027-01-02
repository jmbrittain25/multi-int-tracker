package mht

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// output is what the points of a tree have said.
type output struct {
	id       string // in the points: the tree's, and a letter more if it came back after a drop
	life     int
	shown    bool          // in the output now
	named    map[*det]bool // named as sources and not final yet
	owed     []*det        // final, and not named yet
	seq      int
	written  float64
	kind     wire.Kind
	coasting bool
	leaf     *node // of the last point
}

// report puts out the confirmed tracks of the best hypothesis of a cluster,
// and drops those that left it.
func (tr *Tracker) report(c *cluster) {
	if len(c.hyps) == 0 {
		return
	}
	// Those that give up detections go first, so that a reader never sees a
	// detection in two tracks at once.
	best := c.hyps[0]
	if tr.Trace != nil {
		for i, t := range c.trees {
			l := best.leaf(i)
			if t.out.shown && (l == nil || !l.confirmed || !l.ended && t.out.gives(l)) {
				tr.Trace(tr.describe(c, t))
				break
			}
		}
	}
	for i, t := range c.trees {
		l := best.leaf(i)
		switch {
		case l != nil && l.ended:
			tr.drop(t, l)
		case l == nil || !l.confirmed:
			if t.out.shown {
				tr.hide(t, true)
			}
		case t.out.shown && t.out.gives(l):
			tr.show(t, l)
		}
	}
	for i, t := range c.trees {
		if l := best.leaf(i); l != nil && l.confirmed && !l.ended {
			tr.show(t, l)
		}
	}
}

// gives says whether a leaf lacks a detection that the track named.
func (o *output) gives(l *node) bool {
	n := 0
	l.undecided(func(x *det) {
		if o.named[x] {
			n++
		}
	})
	return n < len(o.named)
}

// show writes a point of a track if it is due: when it is new, when it gave
// up a detection that it had named, when it changed its domain or came back
// from coasting, and otherwise with news at most every PointEvery seconds.
func (tr *Tracker) show(t *tree, l *node) {
	o := &t.out
	first := !o.shown
	if first {
		o.life++
		o.id = t.id
		if o.life > 1 {
			o.id += string(rune('a' + min(o.life-1, 25)))
			tr.Stats.Again++
		}
		o.shown, o.named, o.coasting = true, map[*det]bool{}, false
	}
	var now []*det
	l.undecided(func(x *det) { now = append(now, x) })
	in := map[*det]bool{}
	for _, x := range now {
		in[x] = true
	}
	var withdrawn []*det
	for x := range o.named {
		if !in[x] {
			withdrawn = append(withdrawn, x)
		}
	}
	sources := slices.Clone(o.owed)
	for _, x := range now {
		if !o.named[x] {
			sources = append(sources, x)
		}
	}
	every := max(tr.cfg.PointEvery, 0)
	due := first || len(withdrawn) > 0 || l.kind != o.kind || len(sources) > 0 && (o.coasting || tr.now-o.written >= every)
	status, e := "confirmed", l.est
	if !due {
		if o.coasting || tr.now-l.last <= feedtracker.LifeOf(l.kind).CoastSaid {
			return
		}
		status = "coasting"
		e.Predict(tr.now)
	}
	tr.emit(t, l, status, &e, sources, withdrawn)
	o.named, o.owed, o.kind, o.coasting, o.leaf = in, nil, l.kind, status == "coasting", l
}

// hide drops a track that is no longer in the output. All that it named and
// that is not final it gives up. mind says that it left the best hypothesis,
// rather than went without news.
func (tr *Tracker) hide(t *tree, mind bool) {
	o := &t.out
	if !o.shown {
		return
	}
	var withdrawn []*det
	for x := range o.named {
		withdrawn = append(withdrawn, x)
	}
	if mind {
		tr.Stats.MindDrops++
	}
	e := o.leaf.est
	tr.emit(t, o.leaf, "dropped", &e, nil, withdrawn)
	o.shown, o.named = false, nil
}

// drop ends a track that went without news. Should a hypothesis in which it
// had news become the best, it comes back under another id.
func (tr *Tracker) drop(t *tree, l *node) {
	if t.out.shown {
		t.out.leaf = l
		tr.hide(t, false)
	}
}

func (tr *Tracker) emit(t *tree, l *node, status string, e *feedtracker.Estimate, sources, withdrawn []*det) {
	o := &t.out
	o.seq++
	p := feed.TrackPoint{Status: status, Hits: l.hits}
	p.ID, p.Kind, p.State = o.id, e.Kind(), e.State()
	if status != "dropped" {
		p.Projected = e.Projected()
	}
	if l.feat != nil {
		p.Classes, p.Length, p.LengthSigma = l.feat.Say()
	}
	p.Sources = ids(sources)
	p.Withdrawn = ids(withdrawn)
	tr.Stats.Withdrawn += len(withdrawn)
	for _, x := range withdrawn {
		tr.Stats.WithdrawnAge = append(tr.Stats.WithdrawnAge, tr.now-x.t)
	}
	tr.Stats.Points++
	p.Issued = int64(math.Round(tr.now * 1000))
	o.written = tr.now
	tr.out = append(tr.out, feedtracker.Point{File: fmt.Sprintf("%s-%d", o.id, o.seq), TrackPoint: p})
}

// ids lists detections in order of measurement.
func ids(xs []*det) []string {
	if len(xs) == 0 {
		return nil
	}
	slices.SortFunc(xs, func(a, b *det) int { return cmp.Or(cmp.Compare(a.t, b.t), cmp.Compare(a.d.ID, b.d.ID)) })
	o := make([]string, len(xs))
	for i, x := range xs {
		o[i] = x.d.ID
	}
	return o
}

// describe tells the state of a cluster, for Trace.
func (tr *Tracker) describe(c *cluster, about *tree) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%.0f: %s gives up detections; cluster %d, %d trees, %d undecided scans\n", tr.now, about.out.id, c.id, len(c.trees), len(c.scans))
	for k, h := range c.hyps {
		fmt.Fprintf(&b, "  hyp %d score %.2f:", k, h.score)
		for i, l := range h.leaves {
			if l == nil {
				continue
			}
			var ds []string
			l.undecided(func(x *det) { ds = append(ds, strings.TrimPrefix(x.d.ID, "mti-")) })
			fmt.Fprintf(&b, " %s[h%d llr %.1f sup %.1f c%v %v]", c.trees[i].id, l.hits, l.llr, l.support, l.confirmed, ds)
		}
		b.WriteByte('\n')
	}
	return b.String()
}
