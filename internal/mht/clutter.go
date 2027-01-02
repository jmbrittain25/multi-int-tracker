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
}

type clutterCount struct {
	looks, alarms float64 // forgetting counts
	t             float64 // time of the counts
	base          float64 // false alarms for each look, to start from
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
func (c *clutterLearner) falseAlarm(mode string, t float64) { c.at(mode, t).alarms++ }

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
