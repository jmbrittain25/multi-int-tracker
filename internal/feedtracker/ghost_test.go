package feedtracker

import (
	"fmt"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// A low aircraft that the search of the surface also sees must not get a second
// track where that search puts it.
func TestSurfaceGhostOfAircraft(t *testing.T) {
	const speed, height = 120.0, 1500.0
	// The radar flies east, 400 km south of the aircraft and 500 km up.
	radar := func(at float64) (pos, vel geo.Vec3) {
		lon, lat := geo.Step(34, 33, 7000*(at-60), -4e5)
		pos = geo.ToECEF(lon, lat, 5e5)
		lon, lat = geo.Step(34, 33, 7000*(at-60+1), -4e5)
		return pos, geo.ToECEF(lon, lat, 5e5).Sub(pos)
	}
	// detect makes a detection of something at a place and height.
	n := 0
	detect := func(secs float64, mode string, lon, lat, alt, ve float64) *feed.Detection {
		n++
		pos, vel := radar(secs)
		p := geo.ToECEF(lon, lat, alt)
		sight := p.Sub(pos)
		rng := sight.Norm()
		axes := geo.ENU(lon, lat)
		cov := geo.Cov3{30 * 30, 0, 0, 30 * 30, 0, 9}
		if mode == "air" {
			cov[5] = 100 * 100
		}
		return &feed.Detection{
			Header: feed.Header{ID: fmt.Sprintf("mti-%06d", n), Feed: feed.MTI, Collected: at(secs), Available: at(secs + 1), Sensor: "TEST"},
			Mode:   mode, Dwell: fmt.Sprint(mode, int(secs*10)), Position: feed.FromENU(lon, lat, alt, cov), Platform: feed.Platform{Pos: pos, Vel: vel},
			Range: rng, RangeSigma: 15, CrossSigma: 30, RangeRate: ve * sight.Mul(&axes)[0] / rng, RateSigma: 0.3, RCS: 10, RCSSigma: 1, Grazing: 50,
		}
	}
	// ground finds where the surface search puts it: on the ground at the same
	// range and angle, which here is some way towards the radar.
	ground := func(at, lon, lat float64) (float64, float64) {
		pos, _ := radar(at)
		rng := geo.ToECEF(lon, lat, height).Sub(pos).Norm()
		lo, hi := 0.0, 5000.0
		for range 40 {
			mid := (lo + hi) / 2
			x, y := geo.Step(lon, lat, 0, -mid)
			if geo.ToECEF(x, y, 0).Sub(pos).Norm() > rng {
				lo = mid
			} else {
				hi = mid
			}
		}
		return geo.Step(lon, lat, 0, -lo)
	}
	tr := NewTracker()
	where := func(at float64) (float64, float64) { return geo.Step(34, 33, speed*(at-60), 0) }
	for at := 0.0; at <= 60; at += 5 {
		lon, lat := where(at)
		tr.Add(detect(at, "air", lon, lat, height, speed))
	}
	tr.Finish()
	if c, _, _ := tr.Count(); c != 1 {
		t.Fatalf("%d confirmed tracks of the aircraft, want 1", c)
	}
	lon, lat := where(62)
	x, y := ground(62, lon, lat)
	if d := geo.Distance(x, y, lon, lat); d < 500 || d > 3000 {
		t.Fatalf("the surface search would put it %.0f m away", d)
	}
	ghost := detect(62, "ground", x, y, 0, speed)
	ghost.Range = geo.ToECEF(lon, lat, height).Sub(ghost.Platform.Pos).Norm()
	m := fromDetection(ghost, &radarLook{})
	if !tr.ghost(ghost, &m) {
		t.Errorf("the aircraft seen by the surface search is taken for another thing")
	}
	// A vehicle beside it, going the same way, is another thing.
	x2, y2 := geo.Step(x, y, 2500, 0)
	other := detect(62, "ground", x2, y2, 0, speed/4)
	m = fromDetection(other, &radarLook{})
	if tr.ghost(other, &m) {
		t.Error("another thing 2.5 km along is taken for the aircraft")
	}
}
