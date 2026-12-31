package feedtracker

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// This file lends the motion model of this tracker to the others in the
// repository (internal/mht): the same filter, the same domains, the same view of
// a detection, so that the trackers differ only in how they associate.

// Estimate is the belief about one object at one time: the interacting multiple
// model filter of filter.go. It is a plain value; a copy is independent.
type Estimate struct{ e estimate }

// Observation is one radar detection as the filter takes it.
type Observation struct {
	o    observation
	look radarLook
}

// Observe prepares a detection for the filter, with the error of an extended
// target along the line of sight.
func Observe(d *feed.Detection) *Observation {
	l := look(d)
	m := fromDetection(d, &l)
	return &Observation{o: m.observation(), look: l}
}

// T is the time of measurement, in seconds since 1970.
func (o *Observation) T() float64 { return o.o.t }

// Kind is what the detection most likely is: air from the search mode, land or
// sea from the coastline.
func (o *Observation) Kind() wire.Kind { return o.o.kind }

// Place is where it was measured, and one sigma of that on the ground.
func (o *Observation) Place() (lon, lat, sigma float64) {
	return o.o.lon, o.o.lat, math.Sqrt(o.o.ee + o.o.nn)
}

// Gate is the squared distance that 99.9 % of true matches stay within.
func (o *Observation) Gate() float64 { return o.o.gate() }

// Rows tells how many scalar measurements the observation holds: the
// likelihoods of Update are densities over as many dimensions.
func (o *Observation) Rows() int { return o.o.n }

// Background is the log density of things that no track knows yet where o was
// seen, for a tracker that began at first and is now at now: the density of
// untracked objects of its domain, and the chance of the speed towards the radar
// for one of unknown velocity.
func Background(o *Observation, first, now float64) float64 { return background(&o.o, first, now) }

// Begin starts a belief from one detection.
func Begin(o *Observation) Estimate { return Estimate{begin(&o.o)} }

// Update moves the belief to the time of o, forwards or back, and takes o in. It
// gives the squared distance and the log likelihood of o, with the chance that
// the domain fits, as the basic tracker compares a detection with a track. If o
// is out of reach, far is true and the belief is only moved.
func (e *Estimate) Update(o *Observation) (d2, logL float64, far bool) {
	p := 1.0
	if o.o.kind != wire.Unknown {
		p = 0
		for _, k := range kinds {
			p += e.e.domain[k] * o.o.is[k]
		}
	}
	e.e.predict(dynamicsFor(e.e.kind(), o.o.kind), o.o.t)
	if e.e.far(&o.o) {
		return math.Inf(1), math.Inf(-1), true
	}
	d2, logL = e.e.correct(&o.o)
	return d2, logL + math.Log(p+1e-4), false
}

// Predict moves the belief to time t as a thing of its own kind.
func (e *Estimate) Predict(t float64) { e.e.predict(e.e.kind(), t) }

// T is the time of the belief.
func (e *Estimate) T() float64 { return e.e.t }

// Kind is the likeliest domain.
func (e *Estimate) Kind() wire.Kind { return e.e.kind() }

// Place gives where it is and one sigma on the ground, at the time of the belief.
func (e *Estimate) Place() (lon, lat, sigma float64) {
	g := e.e.merged()
	return g.lon, g.lat, math.Sqrt(g.p[0][0] + g.p[1][1])
}

// Spread is the larger one sigma of east and north, as tracks are dropped by it.
func (e *Estimate) Spread() float64 {
	g := e.e.merged()
	return math.Sqrt(max(g.p[0][0], g.p[1][1]))
}

// Course is the heading in radians from north, its sigma, and the speed.
func (e *Estimate) Course() (course, sigma, speed float64) {
	g := e.e.merged()
	speed = math.Hypot(g.v[0], g.v[1])
	return math.Atan2(g.v[0], g.v[1]), math.Sqrt((g.p[3][3]+g.p[4][4])/2) / max(speed, 0.1), speed
}

// Radial is the speed away from a radar at pos (Earth-fixed), and its sigma.
func (e *Estimate) Radial(pos geo.Vec3) (mean, sigma float64) {
	g := e.e.merged()
	los := geo.ToECEF(g.lon, g.lat, g.alt).Sub(pos)
	r := geo.ENU(g.lon, g.lat)
	u := los.Scale(1 / los.Norm()).Mul(&r)
	v := 0.0
	for i := range 3 {
		mean += u[i] * g.v[i]
		for j := range 3 {
			v += u[i] * g.p[3+i][3+j] * u[j]
		}
	}
	return mean, math.Sqrt(max(v, 0))
}

// State is the belief in the form of the files.
func (e *Estimate) State() wire.State {
	g := e.e.merged()
	return g.state(e.e.t)
}

// Projected gives where it will be, as the basic tracker projects tracks: up
// to 30 minutes ahead, 15 for aircraft.
func (e *Estimate) Projected() []wire.State {
	ahead := []float64{5, 10, 20, 30}
	if e.e.kind() == wire.Air {
		ahead = []float64{2, 5, 10, 15}
	}
	f := e.e
	from, motion := f.t, f.kind()
	var o []wire.State
	for _, m := range ahead {
		f.predict(motion, from+m*60)
		g := f.merged()
		o = append(o, g.state(f.t))
	}
	return o
}

// Ghost says whether a detection of the surface search is the echo of an
// aircraft that air follows, put on the ground short of it.
func Ghost(d *feed.Detection, air *Estimate) bool {
	return d.Mode != "air" && air.e.kind() == wire.Air && ghostOf(d, air.e)
}

// Vmax is the highest speed of a domain, m/s, for a first rough gate.
func Vmax(k wire.Kind) float64 { return domains[max(k, wire.Ground)].vmax }

// Life holds the times in seconds after which the basic tracker gives up a track
// of a domain: a tentative one, a confirmed one in its output (coasting) and
// altogether; and the sigma in metres beyond which it is lost.
type Life struct {
	Tentative, CoastSaid, Coast, MaxSigma float64
}

// LifeOf gives the Life of a domain.
func LifeOf(k wire.Kind) Life {
	l := &lives[max(k, wire.Ground)]
	return Life{l.tentative, l.coastSaid, l.coast, l.maxSigma}
}

// Assign solves the assignment problem: each row gets a column of its own so
// that the sum of costs is least. There must be at least as many columns as rows.
func Assign(cost [][]float64) []int { return assign(cost) }
