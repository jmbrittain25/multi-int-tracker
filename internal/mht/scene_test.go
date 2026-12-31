package mht

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

var t0 = time.Date(2027, 1, 4, 0, 0, 0, 0, time.UTC)

func at(s float64) time.Time { return t0.Add(time.Duration(s*1e3) * time.Millisecond) }

// thing moves in a straight line, or turns at a time.
type thing struct {
	name           string
	mode           string
	lon, lat, alt  float64
	speed, course  float64 // m/s, radians from north
	from, until    float64 // seconds in which it is seen
	turnAt, turnTo float64
}

func (x *thing) at(t float64) (lon, lat, course float64) {
	if x.turnAt > 0 && t > x.turnAt {
		lon, lat = geo.Step(x.lon, x.lat, x.speed*x.turnAt*math.Sin(x.course), x.speed*x.turnAt*math.Cos(x.course))
		d := t - x.turnAt
		lon, lat = geo.Step(lon, lat, x.speed*d*math.Sin(x.turnTo), x.speed*d*math.Cos(x.turnTo))
		return lon, lat, x.turnTo
	}
	lon, lat = geo.Step(x.lon, x.lat, x.speed*t*math.Sin(x.course), x.speed*t*math.Cos(x.course))
	return lon, lat, x.course
}

type scene struct {
	r     *rand.Rand
	n     int
	items []any
	truth map[string]string
	delay func() float64
}

func newScene(seed uint64) *scene {
	s := &scene{r: rand.New(rand.NewPCG(seed, 1)), truth: map[string]string{}}
	s.delay = func() float64 { return 3 + s.r.Float64() }
	return s
}

// look detects every thing that is seen at t, in one dwell; pd is the chance
// of each detection.
func (s *scene) look(things []*thing, t, pd float64) {
	dwell := fmt.Sprintf("D-%d", int(t*1000))
	for _, x := range things {
		if t < x.from || x.until > 0 && t > x.until || s.r.Float64() > pd {
			continue
		}
		lon, lat, course := x.at(t)
		s.n++
		h := feed.Header{ID: fmt.Sprintf("mti-%07d", s.n), Feed: feed.MTI, Collected: at(t), Available: at(t + s.delay()), Sensor: "TEST"}
		s.truth[h.ID] = x.name
		d := &feed.Detection{Header: h, Mode: x.mode, Dwell: dwell, RateSigma: 0.3, RCS: 30, RCSSigma: 1, Grazing: 40}
		plon, plat := geo.Step(lon, lat, -3e5, 4e5)
		d.Platform.Pos = geo.ToECEF(plon, plat, 5e5)
		d.Platform.Vel = geo.Vec3{0, 7000, 0}
		cov := geo.Cov3{60 * 60, 15 * 60, 0, 40 * 40, 0, 9}
		if x.mode == "air" {
			cov[5] = 300 * 300
		}
		a := s.r.NormFloat64()
		e, n := 60*a, 40*(0.375*a+math.Sqrt(1-0.375*0.375)*s.r.NormFloat64())
		mlon, mlat := geo.Step(lon, lat, e, n)
		d.Position = feed.FromENU(mlon, mlat, x.alt+s.r.NormFloat64()*math.Sqrt(cov[5]), cov)
		rot := geo.ENU(lon, lat)
		los := geo.ToECEF(lon, lat, x.alt).Sub(d.Platform.Pos)
		u := los.Scale(1 / los.Norm()).Mul(&rot)
		d.RangeRate = x.speed*(u[0]*math.Sin(course)+u[1]*math.Cos(course)) + s.r.NormFloat64()*0.3
		d.Range = los.Norm()
		d.LookBearing = geo.Bearing(lon, lat, plon, plat) / geo.Deg
		s.items = append(s.items, d)
	}
}

func (s *scene) play(things []*thing, from, until, revisit, pd float64) {
	for t := from; t < until; t += revisit {
		s.look(things, t, pd)
	}
}

func order(items []any) {
	slices.SortStableFunc(items, func(a, b any) int {
		x, y := a.(*feed.Detection), b.(*feed.Detection)
		return cmp.Or(x.Available.Compare(y.Available), cmp.Compare(x.ID, y.ID))
	})
}

type engine interface {
	Add(any) []feedtracker.Point
	Finish() []feedtracker.Point
}

func run(e engine, items []any) []feedtracker.Point {
	var out []feedtracker.Point
	for _, v := range items {
		out = append(out, e.Add(v)...)
	}
	return append(out, e.Finish()...)
}

func mhtOf(t *testing.T, c Config) *Tracker {
	tr, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func gnn() *feedtracker.Tracker {
	tr := feedtracker.NewTracker()
	tr.Use(feedtracker.NoFeatures, nil)
	return tr
}

// final applies points in order, as a reader of the files does: the newest
// point that names a detection says where it belongs, and withdrawn takes it
// away. It checks that a track withdraws only what it named.
func final(t *testing.T, ps []feedtracker.Point) map[string]string {
	of := map[string]string{}
	named := map[string]map[string]bool{}
	for _, p := range ps {
		for _, w := range p.Withdrawn {
			if !named[p.ID][w] {
				t.Errorf("%s withdraws %s, which it did not name", p.File, w)
			}
			delete(named[p.ID], w)
			if of[w] == p.ID {
				delete(of, w)
			}
		}
		for _, s := range p.Sources {
			if named[p.ID][s] {
				t.Errorf("%s names %s again", p.File, s)
			}
			if named[p.ID] == nil {
				named[p.ID] = map[string]bool{}
			}
			named[p.ID][s] = true
			of[s] = p.ID
		}
	}
	return of
}

// judge counts detections in a track that most of whose detections are of
// another thing, and tracks for each thing.
func (s *scene) judge(of map[string]string) (wrong, given int, tracks map[string]int) {
	votes := map[string]map[string]int{}
	for d, tk := range of {
		if votes[tk] == nil {
			votes[tk] = map[string]int{}
		}
		votes[tk][s.truth[d]]++
	}
	main := map[string]string{}
	tracks = map[string]int{}
	for _, tk := range sortedKeys(votes) {
		best, n := "", 0
		for _, x := range sortedKeys(votes[tk]) {
			if votes[tk][x] > n {
				best, n = x, votes[tk][x]
			}
		}
		main[tk] = best
		tracks[best]++
	}
	for d, tk := range of {
		given++
		if s.truth[d] != main[tk] {
			wrong++
		}
	}
	return
}

func sortedKeys[V any](m map[string]V) []string {
	var o []string
	for k := range m {
		o = append(o, k)
	}
	slices.Sort(o)
	return o
}
