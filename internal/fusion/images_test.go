package fusion

import (
	"fmt"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// moored reports a ship at rest every ten minutes from one time to another.
func moored(c *Checker, address string, v vessel, from, to float64, edit func(s float64, r *feed.Report)) {
	v.speed = 0
	for s := from; s <= to; s += 600 {
		c.Report(says(address, v, s, func(r *feed.Report) {
			if edit != nil {
				edit(s, r)
			}
		}))
	}
}

// pictured is what the classifier says of a thing in an image at a time, east
// and north of where it is.
func pictured(image string, n int, v vessel, s, east, north float64, class string) *feed.Classified {
	lon, lat := geo.Step(v.lon, v.lat, east, north)
	x := &feed.Classified{Image: image, Position: feed.FromENU(lon, lat, 0, geo.Cov3{9, 0, 0, 9, 0, 9}), Domain: "maritime",
		Classes: []feed.Guess{{Name: class, Prob: 0.95}, {Name: Other, Prob: 0.05}}}
	x.ID, x.Sensor, x.Feed = fmt.Sprintf("cls-%s-%d", image, n), "ATR-OPTICAL", feed.Classification
	x.Collected = testStart.Add(time.Duration(s) * time.Second)
	x.Available = x.Collected.Add(time.Hour)
	return x
}

func judgedOf(c *Checker) map[string]float64 {
	o := map[string]float64{}
	for _, j := range c.Judgments() {
		o[j.ID] = j.Right
	}
	return o
}

// A sender that lies about its kind is no reference for the classifier: a
// classifier that says what the thing truly is must not be blamed for it.
func TestFalseKindDoesNotBlameClassifier(t *testing.T) {
	c := NewChecker(nil)
	tanker := vessel{33.0, 33.5, 0, 0}
	liar := vessel{33.01, 33.5, 0, 0} // a kilometre east
	moored(c, "100", tanker, 0, 3*hour, func(_ float64, r *feed.Report) { r.Type, r.Length, r.Beam = "Tanker", 240, 42 })
	moored(c, "200", liar, 0, 3*hour, func(s float64, r *feed.Report) {
		r.Type, r.Length, r.Beam = "Tanker", 240, 42
		if s > hour {
			r.Type, r.Length, r.Beam = "Fishing", 24, 7
		}
	})
	c.Classified(pictured("img-1", 1, tanker, 2*hour, 3, -2, "tanker"))
	c.Classified(pictured("img-1", 2, liar, 2*hour, -2, 4, "tanker"))
	c.Run(secondsAt(3*hour + judgeAfter + 1))
	got := judgedOf(c)
	if r, ok := got["cls-img-1-1"]; !ok || r != 1 {
		t.Errorf("the tanker that says what it is: judged %v (%v)", r, ok)
	}
	if r, ok := got["cls-img-1-2"]; ok {
		t.Errorf("held against the word of a liar: %v", r)
	}
}

// A sender whose kind is trusted is the reference where radar cannot tell: a
// classifier that disagrees with it is wrong.
func TestTrustedKindJudges(t *testing.T) {
	c := NewChecker(nil)
	tanker := vessel{33.0, 33.5, 0, 0}
	moored(c, "100", tanker, 0, 3*hour, func(_ float64, r *feed.Report) { r.Type, r.Length, r.Beam = "Tanker", 240, 42 })
	c.Classified(pictured("img-1", 1, tanker, 2*hour, 3, -2, "fishing_boat"))
	c.Run(secondsAt(3*hour + judgeAfter + 1))
	if r, ok := judgedOf(c)["cls-img-1-1"]; !ok || r != 0 {
		t.Errorf("judged %v (%v)", r, ok)
	}
}

// An image that is off by more than its things are apart pairs nothing when it
// shows one thing alone, and pairs each thing with its own when several of them
// show the shift.
func TestMisplacedImage(t *testing.T) {
	c := NewChecker(nil)
	tanker := vessel{33.0, 33.5, 0, 0}
	boat := vessel{33.0, 33.5, 0, 0}
	boat.lon, boat.lat = geo.Step(tanker.lon, tanker.lat, -120, 0) // a berth to the west
	cargo := vessel{33.0, 33.5, 0, 0}
	cargo.lon, cargo.lat = geo.Step(tanker.lon, tanker.lat, 0, 400)
	moored(c, "100", tanker, 0, 3*hour, func(_ float64, r *feed.Report) { r.Type, r.Length, r.Beam = "Tanker", 240, 42 })
	moored(c, "200", boat, 0, 3*hour, func(_ float64, r *feed.Report) { r.Type, r.Length, r.Beam = "Fishing", 22, 6 })
	moored(c, "300", cargo, 0, 3*hour, func(_ float64, r *feed.Report) { r.Type, r.Length, r.Beam = "Cargo", 190, 32 })
	// One image of the tanker alone, 120 m west: just where the boat is.
	c.Classified(pictured("img-1", 1, tanker, hour, -120, 0, "tanker"))
	// Another, of all three, off by as much.
	c.Classified(pictured("img-2", 1, tanker, 2*hour, -120, 0, "tanker"))
	c.Classified(pictured("img-2", 2, boat, 2*hour, -120, 0, "fishing_boat"))
	c.Classified(pictured("img-2", 3, cargo, 2*hour, -120, 0, "bulk_carrier"))
	c.Run(secondsAt(3*hour + judgeAfter + 1))
	got := judgedOf(c)
	if r, ok := got["cls-img-1-1"]; ok {
		t.Errorf("the image of one thing alone was judged: %v", r)
	}
	for _, id := range []string{"cls-img-2-1", "cls-img-2-2", "cls-img-2-3"} {
		if r, ok := got[id]; !ok || r != 1 {
			t.Errorf("%s: judged %v (%v)", id, r, ok)
		}
	}
	if q := c.shifts["ATR-OPTICAL"]; q == nil || q.N != 1 {
		t.Errorf("shifts measured: %+v", q)
	}
}
