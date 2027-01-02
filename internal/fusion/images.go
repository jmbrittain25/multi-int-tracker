package fusion

import (
	"math"
	"slices"
	"sort"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// The image classifier is judged by what else is known of each thing that it
// names: what radar's looks say of a piece that was there (size, RCS and HRR,
// through the library), and what a sender at that place states of its kind, if
// its word on its kind is trusted. A report whose kind is doubted is never a
// reference, so that false kinds in reports are not held against a good
// classifier. Where the references cannot tell, nothing is judged.
//
// Things in one image share one error of place, that of the image. Where two or
// more of them meet references at the same offset, that offset is the image's
// and is taken out. Otherwise a place is only as good as the images of that
// classifier have shown themselves to be, and a thing is paired only when
// nothing else is near enough to be it.

const (
	kindTrusted  = 0.1        // doubt in what a sender says of its kind below which its word is a reference
	atRest       = 0.5        // m/s
	restSpan     = 3 * 3600.0 // seconds between two reports at rest over which a thing is taken to have stayed
	pictureReach = 1000.0     // metres between a thing in an image and what may be it, for the shift of the image
	sureOf       = 0.8        // belief that a reference must hold in what it names, to judge by
	shiftPrior   = 30.0       // metres on each axis, one sigma, of the shift of an image before any was measured
	shiftPriorN  = 2.0        // images that it counts as
	underWay     = 60.0       // seconds of motion that the place of something moving may be off by in an image
)

// shiftStats are the shifts of the images of one classifier that were measured.
type shiftStats struct {
	SumSq float64 `json:"sum_sq"` // m², east and north together
	N     float64 `json:"images"`
}

// sigma is how far, on each axis, an image of the classifier is likely off
// when nothing in it says by how much.
func (q *shiftStats) sigma() float64 {
	n, s := shiftPriorN, shiftPriorN*2*shiftPrior*shiftPrior
	if q != nil {
		n, s = n+q.N, s+q.SumSq
	}
	return math.Sqrt(s / (2 * n))
}

func (q *shiftStats) add(e, n float64) {
	const most = 200 // the old weighs less
	q.SumSq += e*e + n*n
	q.N++
	if q.N > most {
		q.SumSq *= most / q.N
		q.N = most
	}
}

// candidate is something that may be a thing in an image: a sender, a piece of
// radar, or both.
type candidate struct {
	lon, lat float64
	sigma    float64 // of its place, on each axis
	speed    float64
	th       *thread
	s        *stamp
	p        *Piece
}

// object is one thing that the classifier found in an image.
type object struct {
	x               *feed.Classified
	lon, lat, sigma float64
}

// prior shares of the classes before any evidence.
var classPrior = NewEvidence().Beliefs(logPrior).Class

// judgeImages judges the words of the classifier on images that have waited
// long enough, one image at a time.
func (c *Checker) judgeImages(now float64) {
	var keep []*feed.Classified
	groups := map[string][]*feed.Classified{}
	newest := map[string]float64{}
	var order []string
	for _, x := range c.images {
		k := x.Sensor + "/" + x.Image
		if groups[k] == nil {
			order = append(order, k)
		}
		groups[k] = append(groups[k], x)
		newest[k] = max(newest[k], seconds(x.Available))
	}
	for _, k := range order {
		xs := groups[k]
		// The things of one image are judged together, once all of them are in.
		if seconds(xs[0].Collected) > now-judgeAfter || newest[k] > now-300 {
			keep = append(keep, xs...)
			continue
		}
		c.judgePicture(xs)
	}
	c.images = keep
}

// judgePicture judges the things that the classifier found in one image.
func (c *Checker) judgePicture(xs []*feed.Classified) {
	sensor := xs[0].Sensor
	t := seconds(xs[0].Collected)
	var objs []object
	for _, x := range xs {
		if len(x.Classes) == 0 {
			continue
		}
		cov := x.Position.ENU()
		lon, lat := x.Position.Lon, x.Position.Lat
		if de, dn, ok := c.shiftOf(feed.Classification, sensor); ok {
			lon, lat = geo.Step(lon, lat, -de, -dn)
		}
		objs = append(objs, object{x: x, lon: lon, lat: lat, sigma: math.Sqrt((cov[0] + cov[3]) / 2)})
	}
	if len(objs) == 0 {
		return
	}
	cands := c.candidates(t, objs)
	// The offset of the sensor is estimated from all images as before: from
	// what radar had near, and from the sender that the thing is paired with.
	res := make([][]residual, len(objs))
	for i, o := range objs {
		for _, j := range cands {
			if j.p == nil || j.speed >= 8 {
				continue
			}
			e, n := geo.Offset(j.lon, j.lat, o.x.Position.Lon, o.x.Position.Lat)
			if math.Hypot(e, n) < 1000 {
				res[i] = append(res[i], residual{e, n, j.sigma*j.sigma + o.sigma*o.sigma + 20*20})
			}
		}
	}
	east, north, sigma := c.pictureShift(objs, cands)
	measured := sigma > 0 && sigma < 50
	if measured {
		c.shift(sensor).add(east, north)
	} else {
		east, north, sigma = 0, 0, c.shifts[sensor].sigma()
	}
	pairs := pairUp(objs, cands, east, north, sigma, measured)
	for i, o := range objs {
		j := pairs[i]
		if j < 0 {
			c.residuals(feed.Classification, sensor, res[i])
			continue
		}
		cand := &cands[j]
		if cand.th != nil {
			e, n := geo.Offset(cand.lon, cand.lat, o.x.Position.Lon, o.x.Position.Lat)
			res[i] = append(res[i], residual{e, n, o.sigma*o.sigma + cand.sigma*cand.sigma + 10*10})
		}
		c.residuals(feed.Classification, sensor, res[i])
		ev, by := c.reference(cand)
		if by == "" {
			continue
		}
		if right, ok := verdict(ev, o.x.Classes[0].Name); ok {
			c.judged(feed.Classification, sensor, o.x.Classes[0].Name, o.x.Classes[0].Prob, right, by, o.x.ID, t)
		}
	}
}

func (c *Checker) shift(sensor string) *shiftStats {
	q := c.shifts[sensor]
	if q == nil {
		q = &shiftStats{}
		c.shifts[sensor] = q
	}
	return q
}

// candidates lists what may be the things of an image at its time: senders
// whose places are not doubted, where their reports put them then, and what
// radar had there.
func (c *Checker) candidates(t float64, objs []object) []candidate {
	var lon, lat float64
	for _, o := range objs {
		lon, lat = lon+o.lon/float64(len(objs)), lat+o.lat/float64(len(objs))
	}
	reach := pictureReach
	for _, o := range objs {
		reach = max(reach, geo.Distance(lon, lat, o.lon, o.lat)+pictureReach)
	}
	var o []candidate
	of := map[*thread]int{}
	for _, k := range sortedKeys(c.byKey) {
		th := c.byKey[k]
		if c.unsound(feed.SelfReports, th.key, onPosition) > 0.3 {
			continue
		}
		x, ok := c.whereAt(th, t)
		if !ok || geo.Distance(lon, lat, x.lon, x.lat) > reach {
			continue
		}
		of[th] = len(o)
		o = append(o, x)
	}
	for _, s := range c.states(t, lon, lat, reach, wire.Unknown) {
		sigma := math.Sqrt((s.x.P[0][0] + s.x.P[1][1]) / 2)
		speed := s.x.Speed()
		// What bears out a sender is that sender, if it is at hand.
		if h, ok := c.best[s.p]; ok && h.n >= 2 {
			if i, ok := of[h.th]; ok && geo.Distance(o[i].lon, o[i].lat, s.x.Lon, s.x.Lat) < 3*(o[i].sigma+sigma)+100 {
				if o[i].p == nil {
					o[i].p = s.p
				}
				continue
			}
		}
		o = append(o, candidate{lon: s.x.Lon, lat: s.x.Lat, sigma: sigma + underWay*speed, speed: speed, p: s.p})
	}
	return o
}

// whereAt is where the reports of a thread put it at a time: between two
// reports at rest at one place, or near one report in time.
func (c *Checker) whereAt(th *thread, t float64) (candidate, bool) {
	i := sort.Search(len(th.stamps), func(i int) bool { return th.stamps[i].t > t })
	var a, b *stamp
	if i > 0 {
		a = th.stamps[i-1]
	}
	if i < len(th.stamps) {
		b = th.stamps[i]
	}
	spread := func(s *stamp) float64 {
		v := s.report.Position.ENU()
		return math.Sqrt((v[0] + v[3]) / 2)
	}
	place := func(s *stamp, dt float64) (float64, float64) {
		lon, lat := geo.Step(s.lon, s.lat, s.ve*dt, s.vn*dt)
		if de, dn, ok := c.shiftOf(feed.SelfReports, s.report.Sensor); ok {
			lon, lat = geo.Step(lon, lat, -de, -dn)
		}
		return lon, lat
	}
	if a != nil && b != nil && a.speed < atRest && b.speed < atRest && b.t-a.t < restSpan &&
		geo.Distance(a.lon, a.lat, b.lon, b.lat) < 30+2*(spread(a)+spread(b)) {
		lon, lat := place(a, 0)
		return candidate{lon: lon, lat: lat, sigma: spread(a) + 10, th: th, s: a}, true
	}
	var n *stamp
	for _, s := range []*stamp{a, b} {
		if s != nil && (n == nil || math.Abs(s.t-t) < math.Abs(n.t-t)) {
			n = s
		}
	}
	if n == nil {
		return candidate{}, false
	}
	dt := t - n.t
	if math.Abs(dt) > 600 || n.speed > 3 && math.Abs(dt) > 120 {
		return candidate{}, false
	}
	lon, lat := place(n, dt)
	return candidate{lon: lon, lat: lat, sigma: spread(n) + 10 + 0.2*n.speed*math.Abs(dt) + underWay*n.speed, speed: n.speed, th: th, s: n}, true
}

// pictureShift finds the shift of an image from where its things meet what is
// at rest: the offset at which most of them meet one each. It gives a sigma of
// 0 if fewer than two agree, or if another offset does as well.
func (c *Checker) pictureShift(objs []object, cands []candidate) (east, north, sigma float64) {
	type off struct {
		o, j    int
		e, n, v float64
	}
	var all []off
	for i, o := range objs {
		for j, x := range cands {
			if x.speed >= 2 {
				continue
			}
			e, n := geo.Offset(o.lon, o.lat, x.lon, x.lat)
			if math.Hypot(e, n) < pictureReach {
				all = append(all, off{i, j, e, n, o.sigma*o.sigma + x.sigma*x.sigma})
			}
		}
	}
	// How many things meet one each at an offset, and where they put it.
	meet := func(e, n float64) (k int, se, sn, w float64) {
		used := map[int]bool{}
		for i := range objs {
			best, least := -1, math.Inf(1)
			for q, a := range all {
				if a.o != i || used[a.j] {
					continue
				}
				d := math.Hypot(a.e-e, a.n-n)
				if d < 3*math.Sqrt(a.v)+5 && d/math.Sqrt(a.v) < least {
					best, least = q, d/math.Sqrt(a.v)
				}
			}
			if best >= 0 {
				a := all[best]
				used[a.j] = true
				k++
				se, sn, w = se+a.e/a.v, sn+a.n/a.v, w+1/a.v
			}
		}
		return
	}
	most, at := 0, -1
	for q, a := range all {
		k, _, _, _ := meet(a.e, a.n)
		if k > most || k == most && at >= 0 && math.Hypot(a.e, a.n) < math.Hypot(all[at].e, all[at].n) {
			most, at = k, q
		}
	}
	if most < 2 {
		return 0, 0, 0
	}
	_, se, sn, w := meet(all[at].e, all[at].n)
	east, north = se/w, sn/w
	sigma = math.Sqrt(1/w) + 3
	// Another offset that does as well leaves the shift unknown.
	for _, a := range all {
		if math.Hypot(a.e-east, a.n-north) > 3*sigma+20 {
			if k, _, _, _ := meet(a.e, a.n); k >= most {
				return 0, 0, 0
			}
		}
	}
	return east, north, sigma
}

// pairUp says which candidate each thing of an image is, or -1: one is paired
// with the other only if each is the only one near enough to be the other, once
// the shift of the image is taken out with its sigma. A shift that was not
// measured may be off by far more than its sigma says, and leaves a wider berth.
func pairUp(objs []object, cands []candidate, east, north, sigma float64, measured bool) []int {
	berth := 5.0
	if measured {
		berth = 4
	}
	o := make([]int, len(objs))
	near := make([]int, len(cands)) // things near enough to each candidate to be it
	dist := func(i, j int) float64 {
		lon, lat := geo.Step(objs[i].lon, objs[i].lat, east, north)
		s := math.Sqrt(objs[i].sigma*objs[i].sigma + cands[j].sigma*cands[j].sigma + sigma*sigma)
		return geo.Distance(lon, lat, cands[j].lon, cands[j].lat) / s
	}
	for i := range objs {
		o[i] = -1
		n := 0
		for j := range cands {
			d := dist(i, j)
			if d < berth {
				near[j]++
				n++
			}
			if d < 3 {
				o[i] = j
			}
		}
		if n != 1 {
			o[i] = -1
		}
	}
	for i, j := range o {
		if j >= 0 && near[j] != 1 {
			o[i] = -1
		}
	}
	return o
}

// kindOf says how far what a thread says of its kind can be believed, and
// whether it is a reference to judge by: its kind is little doubted, it never
// changed what it says it is, and its places are not doubted either.
func (c *Checker) kindOf(th *thread) (doubt float64, ok bool) {
	s := c.sources[feed.SelfReports+"/"+th.key]
	if s == nil {
		return 1, false
	}
	stream := c.stream(th.key)
	doubt = max(s.b[onClass].unsound(), c.doubt(stream, onClass))
	held := false
	for _, name := range append([]string{stream}, c.into[stream]...) {
		if f := c.findings[feed.FalseType+" "+feed.SelfReports+"/"+name]; f != nil && !f.Withdrawn {
			held = true
		}
	}
	return doubt, doubt < kindTrusted && !th.restated && !held && s.b[onPosition].unsound() < 0.3
}

// reference is what radar and a trusted sender say of a candidate's kind and
// size, and what it came from: radar, report or both; empty if neither can say.
func (c *Checker) reference(j *candidate) (Evidence, string) {
	ev := NewEvidence()
	by := ""
	if p := j.p; p != nil && p.Ev != nil && len(p.Sides) > 0 {
		ev.Add(p.Ev, 1)
		by = "radar"
	}
	if j.th != nil {
		if doubt, ok := c.kindOf(j.th); ok {
			r := j.s.report
			flat := 0.01 + 0.9*doubt
			if ids, ok := stated[r.Type]; ok {
				var g []feed.Guess
				for _, id := range ids {
					g = append(g, feed.Guess{Name: id, Prob: 1 / float64(len(ids))})
				}
				ev.Add(GuessEvidence(g, flat), 1)
			} else if id := classNamed(r.Type); id != "" {
				ev.Add(GuessEvidence([]feed.Guess{{Name: id, Prob: 1}}, flat), 1)
			}
			if r.Length > 0 {
				ev.Add(SizeEvidence(r.Length, 0.05*r.Length+1, flat), 1)
			}
			if dom := wire.ParseKind(r.Domain); dom != wire.Unknown {
				for i, cell := range Cells {
					if k := &Classes[cell.Class]; k.Kind != dom && k.Also != dom && k.ID != Other {
						ev[i] += math.Log(flat)
					}
				}
			}
			if by == "" {
				by = "report"
			} else {
				by = "both"
			}
		}
	}
	return ev, by
}

// verdict says whether a classifier that names a class is right by the
// evidence of a reference: right if the class is among those the reference
// cannot tell apart, wrong if the reference all but rules it out. A reference
// that is not sure of a few classes judges nothing.
func verdict(ev Evidence, said string) (right float64, ok bool) {
	top, known := classIdx[said]
	if !known {
		return 0, false
	}
	b := ev.Beliefs(logPrior)
	most := slices.Max(b.Class)
	mass, before := 0.0, 0.0
	for i, p := range b.Class {
		if p >= 0.25*most {
			mass += p
			before += classPrior[i]
		}
	}
	switch {
	case mass < sureOf || before > 0.2:
		return 0, false // the reference cannot tell
	case b.Class[top] >= 0.25*most:
		return 1, true
	case b.Class[top] < 0.05:
		return 0, true
	}
	return 0, false
}
