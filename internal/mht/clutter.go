package mht

import "math"

// The density of false alarms is a guess, measured on the base run (clutter,
// in mht.go). Where there is more noise than there, a tracker that keeps the
// guess takes too much of the noise for things; where a gate drops most of it,
// too little. A real tracker learns it as it runs, from detections that no
// confirmed track takes, and often keeps it for each cell of a map (a clutter
// map). This one learns it for each search mode, from what the tracker itself
// calls false in the end:
//
//   - a detection that the best hypothesis gives, when it becomes final, to no
//     track or to a track that is not confirmed;
//   - a detection that no hypothesis gives to any track any more, because the
//     tentative track that had it went without news.
//
// So a new thing whose first detections become final before it is confirmed
// counts as clutter too. That makes the learned density somewhat too high
// where there is little noise; where there is much, it hardly matters.
//
// The counts of false alarms and of looks forget with a time constant of
// clutterMemory. They start as clutterPrior looks at the density measured on
// the base run (times Config.Clutter), which is forgotten as the rest is; one
// look of it stays, so that a mode with no looks for long keeps that density.
// The learned density is never less than a hundredth of it.

const (
	clutterMemory = 1800.0 // seconds
	clutterPrior  = 50.0   // looks
	clutterLeast  = 0.01   // of the base density
)

// clutterLearner counts looks and false alarms for each search mode.
type clutterLearner struct {
	scale float64 // on the base density, to start from
	modes map[string]*clutterCount
	cells map[cellKey]*clutterCell // the clutter map, if one is kept
}

type clutterCount struct {
	looks, alarms float64 // forgetting counts
	t             float64 // time of the counts
	base          float64 // false alarms for each look, to start from
	// For the map: detections and false alarms, with its memory.
	dets, mapAlarms, mapT float64
}

func newClutterLearner(scale float64) *clutterLearner {
	return &clutterLearner{scale: scale, modes: map[string]*clutterCount{}}
}

// at gives the counts of a mode, forgotten up to time t.
func (c *clutterLearner) at(mode string, t float64) *clutterCount {
	n := c.modes[mode]
	if n == nil {
		b := c.scale * baseDensity(mode) * area(mode)
		n = &clutterCount{t: t, base: b, looks: clutterPrior, alarms: clutterPrior * b}
		c.modes[mode] = n
	}
	if t > n.t {
		f := math.Exp(-(t - n.t) / clutterMemory)
		n.looks, n.alarms, n.t = n.looks*f, n.alarms*f, t
	}
	return n
}

// look counts a look of a mode.
func (c *clutterLearner) look(mode string, t float64) { c.at(mode, t).looks++ }

// falseAlarm counts a detection that the tracker called false.
func (c *clutterLearner) falseAlarm(x *det, t float64) {
	c.at(x.d.Mode, t).alarms++
	if c.cells != nil {
		c.cell(x.d.Mode, x.lon, x.lat, t).alarms++
		c.whole(x.d.Mode, t).mapAlarms++
	}
}

// The clutter map. Fixed places give false alarms again and again: coasts,
// patches of land, wind turbines, bright things that stand still. In each cell
// of cellSize degrees, the map counts the detections and those that the
// tracker called false, forgetting with a time constant of mapMemory. Where
// the odds of false against true in a cell are k times those of the whole mode,
// the density of false alarms there is taken to be k times that of the mode,
// as if true things were spread evenly. The counts are pulled towards the
// mode's odds as if mapPrior more detections of that share were in the cell,
// and k stays within mapLeast and mapMost.
const (
	cellSize  = 0.01   // degrees, about a kilometre
	mapMemory = 14400. // seconds
	mapPrior  = 5.0
	mapLeast  = 0.2
	mapMost   = 50.0
)

type cellKey struct {
	mode string
	x, y int32
}

type clutterCell struct {
	dets, alarms, t float64
}

// cell gives the counts of the cell of a place, forgotten up to time t.
func (c *clutterLearner) cell(mode string, lon, lat, t float64) *clutterCell {
	k := cellKey{mode, int32(math.Floor(lon / cellSize)), int32(math.Floor(lat / cellSize))}
	n := c.cells[k]
	if n == nil {
		n = &clutterCell{t: t}
		c.cells[k] = n
	}
	if t > n.t {
		f := math.Exp(-(t - n.t) / mapMemory)
		n.dets, n.alarms, n.t = n.dets*f, n.alarms*f, t
	}
	return n
}

// seen counts a detection in the map, and in its mode.
func (c *clutterLearner) seen(mode string, lon, lat, t float64) {
	c.cell(mode, lon, lat, t).dets++
	c.whole(mode, t).dets++
}

// whole gives the counts of a mode for the map, forgotten up to time t.
func (c *clutterLearner) whole(mode string, t float64) *clutterCount {
	m := c.at(mode, t)
	if t > m.mapT {
		f := math.Exp(-(t - m.mapT) / mapMemory)
		m.dets, m.mapAlarms, m.mapT = m.dets*f, m.mapAlarms*f, t
	}
	return m
}

// local is the log of how much more false alarms the cell of a place has than
// its mode.
func (c *clutterLearner) local(mode string, lon, lat, t float64) float64 {
	m := c.modes[mode]
	if m == nil || m.dets < 100 {
		return 0
	}
	m = c.whole(mode, t)
	k := cellKey{mode, int32(math.Floor(lon / cellSize)), int32(math.Floor(lat / cellSize))}
	if c.cells[k] == nil {
		return 0
	}
	n := c.cell(mode, lon, lat, t)
	share := min(max(m.mapAlarms/m.dets, 1e-3), 1-1e-3)
	odds := (n.alarms + mapPrior*share) / (max(n.dets-n.alarms, 0) + mapPrior*(1-share))
	return math.Log(min(max(odds/(share/(1-share)), mapLeast), mapMost))
}

// prune forgets the cells with next to nothing in them.
func (c *clutterLearner) prune(t float64) {
	for k, n := range c.cells {
		if n.dets*math.Exp(-(t-n.t)/mapMemory) < 0.05 {
			delete(c.cells, k)
		}
	}
}

// baseDensity is the density of false alarms measured on the base run.
func baseDensity(mode string) float64 {
	if c, ok := clutter[mode]; ok {
		return c
	}
	return clutter["ground"]
}

// area is what one look covers, as the base density is spread over it.
func area(mode string) float64 {
	if mode == "air" {
		return footprint * 4000
	}
	return footprint
}

// perLook is the number of false alarms in one look of a mode.
func (c *clutterLearner) perLook(mode string) float64 {
	k := c.modes[mode]
	if k == nil {
		return c.scale * baseDensity(mode) * area(mode)
	}
	return max((k.alarms+k.base)/(k.looks+1), clutterLeast*k.base)
}

// density is the learned density of false alarms of a mode.
func (c *clutterLearner) density(mode string) float64 {
	return c.perLook(mode) / area(mode)
}

// clutterNow gives the false alarms for each look in use, by mode.
func (tr *Tracker) clutterNow() map[string]float64 {
	o := map[string]float64{}
	for m, base := range clutter {
		if tr.clutter != nil {
			o[m] = tr.clutter.perLook(m)
		} else {
			o[m] = base * tr.cfg.Clutter * area(m)
		}
	}
	return o
}

// sample tells Sample what the tracker holds now.
func (tr *Tracker) sample() {
	l := Load{T: tr.now, Clutter: tr.clutterNow()}
	seen := map[*node]bool{}
	for _, c := range tr.clusters {
		if c.dead {
			continue
		}
		l.Clusters++
		l.Trees += len(c.trees)
		l.Hypotheses += len(c.hyps)
		l.Largest = max(l.Largest, len(c.trees))
		for _, h := range c.hyps {
			for _, n := range h.leaves {
				if n != nil && !seen[n] {
					seen[n] = true
					l.Leaves++
				}
			}
		}
	}
	m := &tr.Stats.Most
	m.Leaves, m.Trees, m.Clusters = max(m.Leaves, l.Leaves), max(m.Trees, l.Trees), max(m.Clusters, l.Clusters)
	m.Hypotheses, m.Largest = max(m.Hypotheses, l.Hypotheses), max(m.Largest, l.Largest)
	tr.Sample(l)
}
