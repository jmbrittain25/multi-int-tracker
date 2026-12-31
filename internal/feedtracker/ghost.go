package feedtracker

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// A low aircraft is also seen by the search of the surface, which puts it where
// the ground is at the same range and angle: short of the aircraft by some part
// of its height. Those detections would start a second track beside it, and the
// two then take turns.

// ghost says whether a detection of the surface search is an aircraft that a
// track already follows: at its range, its angle to the radar's path and with
// its speed towards the radar.
func (tr *Tracker) ghost(d *feed.Detection, m *measurement) bool {
	if d.Mode == "air" {
		return false
	}
	if d.Platform.Vel.Norm() == 0 || d.Range == 0 {
		return false
	}
	for _, t := range tr.live {
		// What is this far from the place of the detection cannot be it.
		if t.dead || !t.confirmed || len(t.past) == 0 || !t.near(m.lon, m.lat, m.t, 15e3) {
			continue
		}
		i := max(t.before(m.t), 0)
		e := t.past[i].after.estimate()
		if e.kind() != wire.Air || math.Abs(m.t-e.t) > 120 {
			continue
		}
		if ghostOf(d, e) {
			return true
		}
	}
	return false
}

// ghostOf says whether d is the echo of an aircraft believed to be as e: at its
// range, its angle to the radar's path and with its speed towards the radar.
func ghostOf(d *feed.Detection, e estimate) bool {
	speed := d.Platform.Vel.Norm()
	if speed == 0 || d.Range == 0 || math.Abs(seconds(d.Collected)-e.t) > 120 {
		return false
	}
	along := d.Platform.Vel.Scale(1 / speed)
	e.predict(wire.Air, seconds(d.Collected))
	g := e.merged()
	a := geo.ToECEF(g.lon, g.lat, g.alt)
	sight := a.Sub(d.Platform.Pos)
	r := sight.Norm()
	sight = sight.Scale(1 / r)
	axes := geo.ENU(g.lon, g.lat)
	// The variance of the track along a direction.
	variance := func(u geo.Vec3, block int) float64 {
		l := u.Mul(&axes)
		s := 0.0
		for i := range 3 {
			for j := range 3 {
				s += l[i] * g.p[block+i][block+j] * l[j]
			}
		}
		return max(s, 0)
	}
	if math.Abs(r-d.Range) > 100+3*math.Sqrt(variance(sight, 0)) {
		return false
	}
	// The angle to the path, which the radar measures, as metres across.
	across := along.Sub(sight.Scale(along.Dot(sight)))
	n := across.Norm()
	if n == 0 {
		return false
	}
	across = across.Scale(1 / n)
	u := d.Position
	du := geo.ToECEF(u.Lon, u.Lat, u.Alt).Sub(d.Platform.Pos)
	off := r * (sight.Dot(along) - du.Dot(along)/du.Norm()) / n
	if math.Abs(off) > 200+3*math.Hypot(math.Sqrt(variance(across, 0)), d.CrossSigma) {
		return false
	}
	v := geo.Vec3{g.v[0], g.v[1], g.v[2]}
	local := sight.Mul(&axes)
	radial := v.Dot(local)
	return math.Abs(radial-d.RangeRate) <= 3+3*math.Hypot(math.Sqrt(variance(sight, 3)), d.RateSigma)
}
