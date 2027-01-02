package fusion

import (
	"fmt"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Cutter turns the output of the tracker into pieces. It needs nothing from the
// tracker but its track points: which detections stand behind each of them. The
// states of the tracker are not used as measurements, because they hold the same
// detections and would count them twice.
//
// A tracker may change its mind. The newest point that names a detection says
// where it belongs: a detection that another track named before moves to the
// newer one, and one that its track withdraws is free again, for another track
// or as a detection without a track. Pieces that lose detections are finished
// again; one that loses all of them is taken out.
type Cutter struct {
	cut   Cut
	hits  map[string]*Hit // detections that no track has claimed yet
	open  map[string]*Piece
	parts map[string]int
	gate  *GateModel
	held  map[string]holding // claimed detections, while the tracker may still move them
	order []claimed          // the same, in the order of their claims, to forget them
	now   float64
	Mind  Minds
}

type holding struct {
	p  *Piece
	at float64
}

type claimed struct {
	id string
	at float64
}

// Minds counts how the tracker changed its mind.
type Minds struct {
	Taken     int // detections that another track named before
	Withdrawn int // detections that their track gave up
	Late      int // the same, for detections not held: older than Cut.Hold, or false alarms left out
	Emptied   int // pieces that lost all their detections
}

func NewCutter(c Cut, gate *GateModel) *Cutter {
	return &Cutter{cut: c, hits: map[string]*Hit{}, open: map[string]*Piece{}, parts: map[string]int{}, gate: gate, held: map[string]holding{}}
}

// Detect remembers a detection until a track claims it.
func (c *Cutter) Detect(d *feed.Detection) *Hit {
	h := NewHit(d)
	h.bogus = c.gate.Prob(GateFeatures(d, h.Water))
	c.hits[d.ID] = h
	return h
}

// Unclaimed takes out the detections that arrived before t and that no track
// wanted until now.
func (c *Cutter) Unclaimed(t float64) []*Hit {
	var o []*Hit
	for _, id := range sortedKeys(c.hits) {
		if h := c.hits[id]; h.arrived < t {
			o = append(o, h)
			delete(c.hits, id)
		}
	}
	return o
}

// forget lets go of claims older than the time in which a tracker may change
// its mind.
func (c *Cutter) forget(now float64) {
	n := 0
	for n < len(c.order) && c.order[n].at < now-c.cut.Hold {
		x := c.order[n]
		if h, ok := c.held[x.id]; ok && h.at == x.at {
			delete(c.held, x.id)
		}
		n++
	}
	c.order = c.order[n:]
}

// Track takes one track point and returns the pieces that it changed.
func (c *Cutter) Track(tp *feed.TrackPoint) []*Piece {
	var changed []*Piece
	mark := func(p *Piece) {
		if p != nil && !slices.Contains(changed, p) {
			changed = append(changed, p)
		}
	}
	c.now = max(c.now, float64(tp.Issued)/1000)
	c.forget(c.now)
	for _, id := range tp.Withdrawn {
		h, ok := c.held[id]
		if !ok {
			c.Mind.Late++
			continue
		}
		if h.p.Track != tp.ID {
			continue // a newer point of another track named it
		}
		c.Mind.Withdrawn++
		delete(c.held, id)
		if x := h.p.take(id); x != nil {
			x.left = h.p
			c.hits[id] = x // free again
			c.lost(h.p)
			mark(h.p)
		}
	}
	p := c.open[tp.ID]
	for _, id := range tp.Sources {
		h := c.hits[id]
		var from *Piece // that had it before
		if h != nil {
			delete(c.hits, id)
			from, h.left = h.left, nil
		} else if was, ok := c.held[id]; ok && was.p.Track != tp.ID {
			// The tracker changed its mind: it belongs to this track now.
			if h = was.p.take(id); h == nil {
				continue
			}
			c.Mind.Taken++
			from = was.p
			c.lost(was.p)
			mark(was.p)
		} else {
			continue // not a detection, or claimed already
		}
		if h.bogus > 0.95 {
			continue
		}
		was := p
		if p != nil && h.Obs.T >= p.Hits[len(p.Hits)-1].Obs.T {
			lead, close := tp.Close[id]
			if c.cut.splitAt(p, h) || close && lead < c.cut.Close {
				p.done = true
				mark(p) // a last time
				p = nil
			}
		}
		if p == nil {
			part := c.parts[tp.ID]
			c.parts[tp.ID]++
			p = &Piece{ID: fmt.Sprintf("%s.%d", tp.ID, part), Track: tp.ID, Part: part, Kind: kindOf(h)}
			c.open[tp.ID] = p
			if was != nil {
				was.next = p
			}
		}
		p.insert(h)
		if from != nil {
			p.moved = true
			if from.lostTo == nil {
				from.lostTo = map[string]int{}
			}
			from.lostTo[p.ID]++
		}
		c.held[id] = holding{p, c.now}
		c.order = append(c.order, claimed{id, c.now})
		mark(p)
	}
	if tp.Status == "dropped" && p != nil {
		p.done = true
		mark(p)
		delete(c.open, tp.ID)
	}
	return changed
}

// lost closes a piece that has no detections left: its track begins a new one.
func (c *Cutter) lost(p *Piece) {
	if len(p.Hits) > 0 {
		return
	}
	c.Mind.Emptied++
	p.done = true
	if c.open[p.Track] == p {
		delete(c.open, p.Track)
	}
}

func kindOf(h *Hit) wire.Kind {
	switch {
	case h.Mode == wire.Air:
		return wire.Air
	case h.Water > 0.5:
		return wire.Maritime
	}
	return wire.Ground
}

// insert keeps the hits in order of time: detections can arrive a little late.
func (p *Piece) insert(h *Hit) {
	i := len(p.Hits)
	for i > 0 && p.Hits[i-1].Obs.T > h.Obs.T {
		i--
	}
	p.Hits = append(p.Hits, nil)
	copy(p.Hits[i+1:], p.Hits[i:])
	p.Hits[i] = h
	if i == len(p.Hits)-1 {
		p.lead(i)
		return
	}
	for i := range p.Hits { // it came late: once more from the start
		p.lead(i)
	}
}

// take removes a detection from the piece and returns it, or nil if the piece
// does not have it.
func (p *Piece) take(id string) *Hit {
	i := slices.IndexFunc(p.Hits, func(h *Hit) bool { return h.ID == id })
	if i < 0 {
		return nil
	}
	h := p.Hits[i]
	p.Hits = slices.Delete(p.Hits, i, i+1)
	p.moved = true
	for i := range p.Hits {
		p.lead(i)
	}
	return h
}

// heir is the piece that took most of what a piece lost, if any.
func (p *Piece) heir() string {
	best, n := "", 0
	for _, q := range sortedKeys(p.lostTo) {
		if p.lostTo[q] > n {
			best, n = q, p.lostTo[q]
		}
	}
	return best
}
