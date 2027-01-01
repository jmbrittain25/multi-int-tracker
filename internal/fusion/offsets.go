package fusion

import (
	"fmt"
	"math"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// A sensor or a provider whose places are all off by the same amount shows it
// where its claims meet radar pieces: most of them lie that far from a piece, in
// one direction, while what lies near another piece by chance points anywhere.

const (
	offsetGate = 5000.0 // metres between a claim and a piece that may be the same
	offsetKeep = 500    // claims that are kept of each sensor
)

type residual struct{ e, n, v float64 } // claim minus radar, and variance of each axis

type offsetData struct {
	claims [][]residual
	next   int
	added  int
	feed.Offset
}

func (c *Checker) residuals(feedName, sensor string, r []residual) {
	if len(r) == 0 || sensor == "" {
		return
	}
	k := feedName + "/" + sensor
	d := c.offsets[k]
	if d == nil {
		d = &offsetData{Offset: feed.Offset{Feed: feedName, Source: sensor}}
		c.offsets[k] = d
	}
	if len(d.claims) < offsetKeep {
		d.claims = append(d.claims, r)
	} else {
		d.claims[d.next] = r
		d.next = (d.next + 1) % offsetKeep
	}
	d.added++
}

// estimate finds the common shift by expectation maximisation: each claim is off
// by it from one of its candidates, or from none.
func (d *offsetData) estimate() {
	const outlier = 1.0 / (offsetGate * offsetGate * 4) // per m²: anywhere within the gate
	// Start at the densest candidate.
	var all []residual
	for _, c := range d.claims {
		all = append(all, c...)
	}
	best, most := residual{}, 0.0
	step := max(1, len(all)/300)
	for i := 0; i < len(all); i += step {
		a, n := all[i], 0.0
		for _, b := range all {
			if x := (a.e-b.e)*(a.e-b.e) + (a.n-b.n)*(a.n-b.n); x < 9*(a.v+b.v) && x < 1000*1000 {
				n++
			}
		}
		if n > most {
			best, most = a, n
		}
	}
	e, n := best.e, best.n
	var weight, count float64
	for range 8 {
		var se, sn float64
		weight, count = 0, 0
		for _, c := range d.claims {
			total := 0.1 * outlier
			p := make([]float64, len(c))
			for i, x := range c {
				q := ((x.e-e)*(x.e-e) + (x.n-n)*(x.n-n)) / x.v
				p[i] = 0.9 / float64(len(c)) * math.Exp(-q/2) / (2 * math.Pi * x.v)
				total += p[i]
			}
			top := 0.0
			for i, x := range c {
				w := p[i] / total
				se += w / x.v * x.e
				sn += w / x.v * x.n
				weight += w / x.v
				top = max(top, w)
			}
			count += top
		}
		if weight == 0 {
			break
		}
		e, n = se/weight, sn/weight
	}
	d.East, d.North, d.N = round(e, 1), round(n, 1), int(count)
	d.Sigma = 1e6
	if weight > 0 {
		d.Sigma = round(math.Sqrt(1/weight), 1)
	}
}

// applies says whether an offset is sure and large enough to be taken out.
func applies(o *feed.Offset, least float64, n int) bool {
	return o.N >= n && math.Hypot(o.East, o.North) > max(3*o.Sigma, least)
}

// offsets re-estimates the sensors with new claims and notes findings.
func (c *Checker) estimateOffsets() {
	for _, k := range sortedKeys(c.offsets) {
		d := c.offsets[k]
		if d.added == 0 || len(d.claims) < 20 {
			continue
		}
		d.added = 0
		d.estimate()
		was := d.Applied
		switch d.Feed {
		case feed.SelfReports: // satellite positions: errors of this kind are rare
			d.Applied = d.N >= 50 && math.Hypot(d.East, d.North) > max(4*d.Sigma, 100)
		default:
			d.Applied = applies(&d.Offset, 40, 25)
		}
		s := &source{feed: d.Feed, name: d.Source}
		switch {
		case d.Applied:
			f := c.conclude(feed.SensorOff, s, 1-math.Exp(-math.Hypot(d.East, d.North)/max(d.Sigma, 1)/3), func(f *feed.Finding) {
				f.Detail = shiftWords(d.East, d.North) + " of where radar sees what it reports"
			})
			f.stream = ""
		case was:
			c.withdraw(feed.SensorOff, s, 0.3)
		}
	}
	// Radar against itself.
	east, north, sigma := c.radar.reg.solve()
	for i := range sigma {
		sensor := c.radar.reg.Sensors[i]
		o := &feed.Offset{Feed: feed.MTI, Source: sensor, East: round(east[i], 1), North: round(north[i], 1), Sigma: round(sigma[i], 1), N: int(c.radar.reg.N[i])}
		o.Applied = applies(o, 30, 100)
		was := c.radarOffsets[sensor]
		c.radarOffsets[sensor] = o
		s := &source{feed: feed.MTI, name: sensor}
		switch {
		case o.Applied:
			c.conclude(feed.SensorOff, s, 1-math.Exp(-math.Hypot(o.East, o.North)/max(o.Sigma, 1)/3), func(f *feed.Finding) {
				f.Detail = shiftWords(o.East, o.North) + " of where the other radars see the same things"
			})
		case was != nil && was.Applied:
			c.withdraw(feed.SensorOff, s, 0.3)
		}
	}
}

// shiftWords says an offset in words.
func shiftWords(e, n float64) string {
	part := func(x float64, pos, neg string) string {
		if x < 0 {
			return fmt.Sprintf("%.0f m %s", -x, neg)
		}
		return fmt.Sprintf("%.0f m %s", x, pos)
	}
	parts := []string{}
	if math.Abs(e) >= 1 {
		parts = append(parts, part(e, "east", "west"))
	}
	if math.Abs(n) >= 1 {
		parts = append(parts, part(n, "north", "south"))
	}
	return "places things " + strings.Join(parts, " and ")
}

// offsetList lists the estimates of all sensors with enough claims.
func (c *Checker) offsetList() []feed.Offset {
	o := []feed.Offset{}
	for _, k := range sortedKeys(c.radarOffsets) {
		if x := c.radarOffsets[k]; x.N >= 100 {
			o = append(o, *x)
		}
	}
	for _, k := range sortedKeys(c.offsets) {
		if x := c.offsets[k]; x.N >= 20 {
			o = append(o, x.Offset)
		}
	}
	return o
}

// shiftOf is the error that is taken out of a sensor's places, if it is known.
func (c *Checker) shiftOf(feedName, sensor string) (east, north float64, ok bool) {
	if feedName == feed.MTI {
		if o := c.radarOffsets[sensor]; o != nil && o.Applied {
			return o.East, o.North, true
		}
		return 0, 0, false
	}
	if d := c.offsets[feedName+"/"+sensor]; d != nil && d.Applied {
		return d.East, d.North, true
	}
	return 0, 0, false
}
