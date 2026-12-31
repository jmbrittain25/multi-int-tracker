package fusion

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Checker holds the claims of the feeds against what radar sees, learns how far
// each source can be believed, and says what it found. It takes what the engine
// takes, in the same order, and nothing of what the engine concludes about who
// is who: a claim must not be judged by what it helped to make.
type Checker struct {
	sources      map[string]*source
	retired      map[string][2]float64 // by feed/claim: unsound and count of sources no longer kept
	shares       map[string]float64    // by feed/claim: share of unsound sources
	classifiers  map[string]*calibration
	visibility   [4]float64
	seenKinds    map[string]float64 // the same by domain and stated kind, as far as learned
	radar        *radar
	best         map[*Piece]holder // the thread that each piece bears out most often
	findings     map[string]*finding
	seq          int
	history      []feed.TrustAt
	lastSnapshot float64

	sourceHistory []feed.TrustAt
	detections    int
	rounds        int
	now           float64

	waiting    []*claim               // reports not yet old enough to be judged
	images     []*feed.Classified     // likewise
	intercepts []*feed.Signal         // likewise
	threads    map[string][]*thread   // by system:address
	byKey      map[string]*thread     // by the stream that each makes
	alias      map[string]string      // stream that was merged into another
	into       map[string][]string    // and the other way round
	stamps     map[spot][]*stamp      // reports by time and place, for the classifiers
	suspects   map[string]bool        // threads that may have changed their ID
	hulls      map[string][]string    // who states a size, as far as it matters
	offsets    map[string]*offsetData // by feed/sensor

	radarOffsets map[string]*feed.Offset

	// keep is how long radar and reports are held to judge by, in seconds.
	keep float64

	newClass []string // threads whose claims about their kind changed in trust
	merges   [][2]string
	verdicts []Judgment // the latest words of classifiers that were judged
}

// NewChecker starts from what was learned before, if anything.
func NewChecker(before *TrustState) *Checker {
	c := &Checker{sources: map[string]*source{}, retired: map[string][2]float64{}, shares: map[string]float64{},
		classifiers: map[string]*calibration{}, visibility: [4]float64{0.6, 0.55, 0.75, 0.6}, radar: newRadar(),
		seenKinds: map[string]float64{},
		findings:  map[string]*finding{}, threads: map[string][]*thread{}, byKey: map[string]*thread{}, alias: map[string]string{}, into: map[string][]string{},
		best:   map[*Piece]holder{},
		stamps: map[spot][]*stamp{}, suspects: map[string]bool{}, hulls: map[string][]string{}, offsets: map[string]*offsetData{}, radarOffsets: map[string]*feed.Offset{}}
	c.keep = keepForJudging
	c.load(before)
	return c
}

// radarTrust is what radar is worth: it is the measure of the others.
const radarTrust = 0.99

const (
	judgeAfter          = 900.0 // seconds that a claim waits, so that radar of its time is in
	keepForJudging      = 6 * 3600.0
	leastSeen, mostSeen = 0.3, 0.95
	shiftGate           = 3.0 // m/s between the speed of a claim and of a piece that may be it
)

// The fastest that something of a domain can be expected to move, m/s.
var fastest = [4]float64{50, 50, 25, 330}

// Radar can tell that something moves only above this speed, by domain.
var slowest = [4]float64{2.5, 3, 2.5, 40}

// stamp is one self report, as the checker needs it.
type stamp struct {
	t, lon, lat, ve, vn, speed float64
	report                     *feed.Report
	thread                     *thread
}

// holder is a thread and how many of its reports a piece bears out.
type holder struct {
	th *thread
	n  int
}

// another says whether a piece is held by a thread of something else.
func (c *Checker) another(p *Piece, th *thread) (holder, bool) {
	h, ok := c.best[p]
	return h, ok && h.th != th && c.stream(h.th.key) != c.stream(th.key)
}

// thread is the reports of one address that hang together as the way of one
// thing: two that send the same address make two.
type thread struct {
	key, address string
	stamps       []*stamp // in order of time
	first        float64
	support      map[*Piece]float64 // radar pieces that went with its reports, and how well
	supported    int                // reports that radar bore out
	unsupported  []*stamp           // the latest reports, in a row, that radar did not
	changed      bool               // the support for its class changed
	switches     int                // between it and another of its address
	mergedInto   string
	matches      map[*Piece]int // reports that each piece bore out
	// What radar sees where the reports are not: from where they say, always
	// the same way off.
	offKnown   bool
	offE, offN float64
}

// claim is one report that waits to be judged.
type claim struct {
	s      *stamp
	thread *thread
}

func stampOf(r *feed.Report) *stamp {
	s, k := math.Sincos(r.Course * geo.Deg)
	return &stamp{t: seconds(r.Collected), lon: r.Position.Lon, lat: r.Position.Lat, ve: r.Speed * s, vn: r.Speed * k, speed: r.Speed, report: r}
}

// fits says whether a report can be the same thing as those of a thread, and how
// far it is from where they would put it.
func (th *thread) fits(s *stamp) (bool, float64) {
	dom := wire.ParseKind(s.report.Domain)
	i := sort.Search(len(th.stamps), func(i int) bool { return th.stamps[i].t > s.t })
	miss := 0.0
	for _, j := range [2]int{i - 1, i} {
		if j < 0 || j >= len(th.stamps) {
			continue
		}
		n := th.stamps[j]
		dt := s.t - n.t
		// Only what cannot be splits an address: anything may stop or speed up,
		// and what lands may then report as a thing on the ground.
		if geo.Distance(n.lon, n.lat, s.lon, s.lat) > max(fastest[dom], fastest[wire.ParseKind(n.report.Domain)])*math.Abs(dt)+3000 {
			return false, 0
		}
		lon, lat := geo.Step(n.lon, n.lat, n.ve*dt, n.vn*dt)
		miss = max(miss, geo.Distance(lon, lat, s.lon, s.lat))
	}
	return true, miss
}

func (th *thread) insert(s *stamp) {
	i := sort.Search(len(th.stamps), func(i int) bool { return th.stamps[i].t > s.t })
	th.stamps = slices.Insert(th.stamps, i, s)
	if len(th.stamps) == 1 || s.t < th.first {
		th.first = s.t
	}
	s.thread = th
}

// Report files a self report, and says which stream of the graph it belongs to.
func (c *Checker) Report(r *feed.Report) string {
	address := r.System + ":" + r.Address
	s := stampOf(r)
	var best *thread
	least := math.Inf(1)
	for _, th := range c.threads[address] {
		if ok, miss := th.fits(s); ok && miss < least {
			best, least = th, miss
		}
	}
	if best == nil {
		best = &thread{key: address, address: address, support: map[*Piece]float64{}}
		if n := len(c.threads[address]); n > 0 {
			best.key = fmt.Sprintf("%s#%d", address, n+1)
		}
		c.threads[address] = append(c.threads[address], best)
		c.byKey[best.key] = best
		c.suspects[best.key] = true
	}
	best.insert(s)
	if k := hullOf(r); k != "" && len(c.hulls[k]) < 3 && !slices.Contains(c.hulls[k], address) {
		c.hulls[k] = append(c.hulls[k], address)
	}
	if len(c.threads[address]) > 1 {
		c.shared(address, best, s)
	} else {
		c.learn(c.source(feed.SelfReports, best.key), onIdentity, -0.3)
	}
	k := spotOf(s.t, pieceAge, s.lon, s.lat)
	c.stamps[k] = append(c.stamps[k], s)
	c.waiting = append(c.waiting, &claim{s, best})
	return c.stream(best.key)
}

// stream follows the merges that were made.
func (c *Checker) stream(key string) string {
	for c.alias[key] != "" {
		key = c.alias[key]
	}
	return key
}

// shared notices two things that send one address at once: their reports take
// turns in time.
func (c *Checker) shared(address string, th *thread, s *stamp) {
	type turn struct {
		t  float64
		th *thread
	}
	var all []turn
	for _, x := range c.threads[address] {
		for _, y := range x.stamps {
			all = append(all, turn{y.t, x})
		}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].t < all[j].t })
	// Count the switches between threads that each come back later.
	switches := 0
	for i := 2; i < len(all); i++ {
		if all[i].th == all[i-2].th && all[i].th != all[i-1].th {
			switches++
		}
	}
	if switches > th.switches {
		th.switches = switches
		first := c.threads[address][0]
		src := c.source(feed.SelfReports, first.key)
		p := 1 - math.Pow(0.4, float64(switches))
		if p < 0.8 {
			return
		}
		c.learn(c.source(feed.SelfReports, th.key), onIdentity, 1.5)
		var other *thread
		for _, x := range c.threads[address] {
			if x != th {
				other = x
				break
			}
		}
		d := 0.0
		if len(other.stamps) > 0 {
			i := sort.Search(len(other.stamps), func(i int) bool { return other.stamps[i].t > s.t })
			o := other.stamps[max(0, min(i, len(other.stamps)-1))]
			d = geo.Distance(o.lon, o.lat, s.lon, s.lat)
		}
		f := c.conclude(feed.CopiedID, src, p, func(f *feed.Finding) {
			f.Detail = fmt.Sprintf("two different things send this address by turns, %.0f km apart", d/1000)
			f.Lon, f.Lat = round(s.lon, 5), round(s.lat, 5)
			f.Files = last(f.Files, s.report.ID, 8)
			if f.Since.IsZero() {
				f.Since = s.report.Collected
			}
		})
		f.stream = first.key
	}
}

func last(list []string, x string, n int) []string {
	list = append(list, x)
	if len(list) > n {
		list = list[len(list)-n:]
	}
	return slices.Clone(list)
}

// Detect takes note of a radar detection.
func (c *Checker) Detect(h *Hit) {
	c.detections++
	c.radar.saw(h)
}

// Classified files the word of the classifier on a thing in an image.
func (c *Checker) Classified(x *feed.Classified) { c.images = append(c.images, x) }

// Heard files an interception.
func (c *Checker) Heard(x *feed.Signal) { c.intercepts = append(c.intercepts, x) }

// index takes over pieces that have just been finished.
func (c *Checker) index(pieces []*Piece) {
	for _, p := range pieces {
		c.radar.add(p)
		if p.done {
			c.radar.reg.add(p)
		}
	}
}

// Run judges all that has waited long enough at time now. It returns the
// streams whose trust in what they say of their kind changed, and the streams
// that are one and the same from now on, the first into the second.
func (c *Checker) Run(now float64) (kind []string, merges [][2]string) {
	c.newClass, c.merges = nil, nil
	c.rounds++
	c.now = now
	c.judgeReports(now)
	c.judgeIDs(now)
	c.judgeKinds()
	c.judgeImages(now)
	c.judgeSignals(now)
	if c.rounds%6 == 0 {
		c.estimateOffsets()
	}
	if c.rounds%12 == 0 {
		c.prune(now - c.keep)
	}
	if c.rounds%3 == 0 {
		c.reshare()
	}
	if now-c.lastSnapshot >= 600 {
		c.lastSnapshot = now
		c.reshare()
		c.snapshot(now)
	}
	return c.newClass, c.merges
}

// prune drops what is too old to be judged by, so that a run that goes on for
// days does not grow without end. What was concluded stays.
func (c *Checker) prune(before float64) {
	old := func(s spot, age float64) bool { return float64(s.t+1)*age < before }
	for s := range c.radar.pieces {
		if old(s, pieceAge) {
			delete(c.radar.pieces, s)
			delete(c.radar.held, s)
		}
	}
	for s := range c.radar.looked {
		if old(s, lookAge) {
			delete(c.radar.looked, s)
			delete(c.radar.inAir, s)
		}
	}
	for s := range c.stamps {
		if old(s, pieceAge) {
			delete(c.stamps, s)
		}
	}
	gone := func(p *Piece) bool { return len(p.Path) > 0 && p.Path[len(p.Path)-1].T < before }
	for _, th := range c.byKey {
		// The newest is kept: what comes back is held against it.
		if i := sort.Search(len(th.stamps), func(i int) bool { return th.stamps[i].t >= before }); i > 0 {
			th.stamps = slices.Delete(th.stamps, 0, min(i, len(th.stamps)-1))
		}
		for p := range th.support {
			if gone(p) {
				delete(th.support, p)
			}
		}
		for p := range th.matches {
			if gone(p) {
				delete(th.matches, p)
			}
		}
	}
	for p := range c.best {
		if gone(p) {
			delete(c.best, p)
		}
	}
}

// density is the log density of finding state k near state x.
func density(k, x *Kin) float64 {
	s := k.P.add(&x.P)
	for i := range 2 {
		s[i][i] += 50 * 50
		s[i+2][i+2] += 1.5 * 1.5
	}
	return gauss4(x.minus(k), &s)
}

// pieceState is what radar says of a thing around a time.
type pieceState struct {
	p *Piece
	x Kin
}

// states lists the pieces that radar had near a place around a time, with where
// each was then.
// Claims of things in the air are only borne out by the search for aircraft, and
// claims of things on the surface never by it.
func (c *Checker) states(t, lon, lat, reach float64, claims wire.Kind) []pieceState {
	var o []pieceState
	for _, p := range c.radar.near(t, lon, lat, reach) {
		if claims != wire.Unknown && (p.Kind == wire.Air) != (claims == wire.Air) {
			continue
		}
		x, ok := seenAt(p, t, 300)
		if !ok || geo.Distance(lon, lat, x.Lon, x.Lat) > reach {
			continue
		}
		o = append(o, pieceState{p, x})
	}
	return o
}

// judgeReports holds each report that has waited long enough against what radar
// had there at its time.
func (c *Checker) judgeReports(now float64) {
	var keep []*claim
	for _, x := range c.waiting {
		if x.s.t > now-judgeAfter {
			keep = append(keep, x)
			continue
		}
		c.judgeReport(x)
	}
	c.waiting = keep
}

func (c *Checker) judgeReport(x *claim) {
	s, th := x.s, x.thread
	r := s.report
	dom := wire.ParseKind(r.Domain)
	lon, lat := s.lon, s.lat
	if de, dn, ok := c.shiftOf(feed.SelfReports, r.Sensor); ok {
		lon, lat = geo.Step(lon, lat, -de, -dn)
	}
	cov := r.Position.ENU()
	k := Kin{T: s.t, Lon: lon, Lat: lat, VE: s.ve, VN: s.vn}
	k.P[0][0], k.P[0][1], k.P[1][0], k.P[1][1] = cov[0]+25, cov[1], cov[1], cov[3]+25
	v := sq(0.4 + 0.02*s.speed)
	k.P[2][2], k.P[3][3] = v, v

	const around = 30e3
	states := c.states(s.t, lon, lat, around, dom)
	// For the offset of the provider or station, from where it said.
	var res []residual
	for i := range states {
		y := &states[i].x
		e, n := geo.Offset(y.Lon, y.Lat, s.lon, s.lat)
		if math.Hypot(e, n) < offsetGate && math.Hypot(y.VE-s.ve, y.VN-s.vn) < shiftGate {
			res = append(res, residual{e, n, (y.P[0][0]+y.P[1][1]+k.P[0][0]+k.P[1][1])/2 + 40*40})
		}
	}
	if s.speed > slowest[dom] {
		c.residuals(feed.SelfReports, r.Sensor, res)
	}
	if s.speed < slowest[dom] || !c.radar.around(s.t, lon, lat, dom) {
		return // radar could not have told either way
	}
	sum, top := 0.0, 0.0
	var match *Piece
	gate := 3000 + 6*math.Sqrt(k.P[0][0]+k.P[1][1])
	for i := range states {
		y := &states[i].x
		if geo.Distance(lon, lat, y.Lon, y.Lat) > gate+6*math.Sqrt(y.P[0][0]+y.P[1][1]) {
			continue
		}
		d := math.Exp(density(&k, y))
		sum += d
		if d > top {
			top, match = d, states[i].p
		}
	}
	u := usual[dom]
	// How likely something unrelated is just there with just this speed.
	chance := (float64(len(states)) + 0.5) / (math.Pi * around * around) / (math.Pi * u * u)
	// How often radar has a thing of the kind at hand: a small aircraft much less
	// often than a large one. What was never borne out may be one that radar
	// cannot see, and says less.
	kind := fmt.Sprintf("%d/%s", dom, r.Type)
	q, ok := c.seenKinds[kind]
	if !ok {
		q = c.visibility[dom]
	}
	bears := q
	if th.supported < 2 {
		bears = 0.6 * q
	}
	src := c.source(feed.SelfReports, th.key)
	if th.offKnown {
		// Once the thing is seen elsewhere, radar is asked which of the two
		// places it bears out: nothing at either says nothing.
		shifted := c.support(th, &k, th.offE, th.offN, dom, around, gate)
		c.learn(src, onPosition, clamp(math.Log(((1-bears)+bears*shifted/chance)/((1-bears)+bears*sum/chance)), -4, 3))
	} else {
		ratio := (1 - bears) + bears*sum/chance
		c.learn(src, onPosition, clamp(-math.Log(ratio), -4, 1.5))
	}
	matched := q * sum / chance / ((1 - q) + q*sum/chance)
	p := src.b[onPosition].unsound()
	if p < 0.95 {
		c.seenKinds[kind] = clamp(q+0.01*(matched-q), leastSeen, mostSeen)
		c.visibility[dom] = clamp(c.visibility[dom]+0.002*(matched-c.visibility[dom]), leastSeen, mostSeen)
	}
	th.changed = true // what radar holds of it has grown
	if matched > 0.5 {
		th.supported++
		th.unsupported = nil
	} else {
		th.unsupported = append(th.unsupported, s)
		if len(th.unsupported) > 12 {
			th.unsupported = th.unsupported[1:]
		}
	}
	if matched > 0.8 && match != nil {
		// What radar saw there is what this thread claims to be.
		th.support[match] = max(th.support[match], matched)
		if th.matches == nil {
			th.matches = map[*Piece]int{}
		}
		th.matches[match]++
		if h, ok := c.best[match]; !ok || h.th == th || th.matches[match] > h.n {
			c.best[match] = holder{th, th.matches[match]}
		}
	}
	if !th.offKnown && len(th.unsupported) >= 3 {
		if n, e, north := c.elsewhere(th); n >= 3 && 3*n >= len(th.unsupported) {
			th.offKnown, th.offE, th.offN = true, e, north
			c.learn(src, onPosition, 0.8*float64(min(n, 6)))
			p = src.b[onPosition].unsound()
		}
	}
	// Radar misses much, above all what flies or drives, so absence alone is
	// believed only of ships, or when it goes on long.
	shown := th.offKnown || dom == wire.Maritime || p > 0.97 && len(th.unsupported) >= 10
	switch {
	case p > 0.9 && len(th.unsupported) >= 3 && shown:
		detail := fmt.Sprintf("reports places where radar sees nothing like it, %d times in a row", len(th.unsupported))
		if th.offKnown {
			detail += fmt.Sprintf("; radar sees something moving the same way %s of what it says", strings.TrimPrefix(shiftWords(th.offE, th.offN), "places things "))
		}
		f := c.conclude(feed.FalsePosition, src, p, func(f *feed.Finding) {
			f.Detail = detail
			f.Lon, f.Lat = round(s.lon, 5), round(s.lat, 5)
			f.Files = last(f.Files, r.ID, 8)
			if f.Since.IsZero() {
				f.Since = th.unsupported[0].report.Collected
			}
		})
		f.stream = th.key
	case p < 0.5:
		c.withdraw(feed.FalsePosition, src, p)
	}
}

// support is how well radar bears out a report moved east and north, by what
// bears out no other thread.
func (c *Checker) support(th *thread, k *Kin, east, north float64, dom wire.Kind, around, gate float64) float64 {
	moved := *k
	moved.Lon, moved.Lat = geo.Step(k.Lon, k.Lat, east, north)
	sum := 0.0
	for _, y := range c.states(k.T, moved.Lon, moved.Lat, around, dom) {
		if h, ok := c.another(y.p, th); ok && h.n >= 2 {
			continue
		}
		if geo.Distance(moved.Lon, moved.Lat, y.x.Lon, y.x.Lat) > gate+6*math.Sqrt(y.x.P[0][0]+y.x.P[1][1]) {
			continue
		}
		sum += math.Exp(density(&moved, &y.x))
	}
	return sum
}

// elsewhere looks for the thing that the recent reports of a thread may be of:
// something that moves as they say, always the same way off from where they say,
// and bears out no other thread. It gives how many of the reports it explains,
// and where it is from them.
func (c *Checker) elsewhere(th *thread) (count int, east, north float64) {
	type off struct {
		claim int
		e, n  float64
	}
	var all []off
	for i, s := range th.unsupported {
		if s.speed < 3 {
			continue
		}
		for _, x := range c.states(s.t, s.lon, s.lat, 60e3, wire.ParseKind(s.report.Domain)) {
			if h, ok := c.another(x.p, th); ok && h.n >= 2 {
				continue
			}
			if math.Hypot(x.x.VE-s.ve, x.x.VN-s.vn) < 1.5 {
				e, n := geo.Offset(s.lon, s.lat, x.x.Lon, x.x.Lat)
				if math.Hypot(e, n) > 3000 {
					all = append(all, off{i, e, n})
				}
			}
		}
	}
	for _, a := range all {
		claims := map[int]bool{}
		for _, b := range all {
			if math.Hypot(a.e-b.e, a.n-b.n) < 1500 {
				claims[b.claim] = true
			}
		}
		if len(claims) > count {
			count, east, north = len(claims), a.e, a.n
		}
	}
	return count, east, north
}

// judgeIDs looks for new addresses that go on where another stopped. Radar does
// not care what a thing calls itself: a tracker track that bore out the old
// address and now bears out the new one is the strongest sign. Without it, the
// new one must appear just where and when the old one, moving, would be.
func (c *Checker) judgeIDs(now float64) {
	if len(c.suspects) == 0 {
		return
	}
	keys := sortedKeys(c.byKey)
	for _, key := range sortedKeys(c.suspects) {
		b := c.byKey[key]
		if b == nil || b.mergedInto != "" || now-b.first > 3*3600 {
			delete(c.suspects, key)
			continue
		}
		if len(b.stamps) < 2 && now-b.first < 1800 {
			continue
		}
		start := b.stamps[0]
		system, _, _ := strings.Cut(b.address, ":")
		dom := wire.ParseKind(start.report.Domain)
		after := c.tracks(b, start)
		var best *thread
		score, next := math.Inf(1), math.Inf(1)
		for _, k := range keys {
			a := c.byKey[k]
			if a == b || a.address == b.address || a.mergedInto != "" || !strings.HasPrefix(a.address, system+":") {
				continue
			}
			end := a.stamps[len(a.stamps)-1]
			dt := start.t - end.t
			// The same hull: what a transmitter says of its size seldom changes
			// when it takes another address. Sizes that many state say nothing.
			hull := sameHull(end.report, start.report) && len(c.hulls[hullOf(start.report)]) <= 2
			if dt <= 0 || dt > 3600 && !hull || dt > 4*3600 || end.report.Domain != start.report.Domain || otherSize(end.report, start.report) {
				continue
			}
			every := 1200.0
			if n := len(a.stamps); n > 2 {
				every = (end.t - a.first) / float64(n-1)
			}
			if dt > 3*every+900 && !hull || now-end.t < max(2*every, 1800) {
				continue // it came too late, or the old one may yet report
			}
			lon, lat := geo.Step(end.lon, end.lat, end.ve*dt, end.vn*dt)
			sigma := 200 + 0.2*max(end.speed, start.speed)*dt
			if dom == wire.Air {
				sigma = 1000 + 0.05*max(end.speed, start.speed)*dt
			}
			d := geo.Distance(lon, lat, start.lon, start.lat)
			dv := math.Hypot(end.ve-start.ve, end.vn-start.vn)
			shared := false
			if end.speed >= 2 && start.speed >= 2 {
				for t := range c.tracks(a, end) {
					shared = shared || after[t]
				}
			}
			x := d/sigma + dv/max(3, 0.2*end.speed)
			if end.report.Type != start.report.Type {
				x++
			}
			switch {
			case hull && d < 3*sigma+100:
				x -= 4
			case shared && d < 3*sigma+1000:
				x -= 4
			case end.speed < 2 || len(a.stamps) < 3 || d > 2*sigma || dv > max(2, 0.15*end.speed):
				continue // at rest, or too little known: many are alike
			}
			if x < score {
				best, score, next = a, x, score
			} else if x < next {
				next = x
			}
		}
		if now-b.first > 3600 {
			delete(c.suspects, key) // decided, one way or the other
		}
		if best == nil || next < score+1 {
			continue
		}
		delete(c.suspects, key)
		c.merge(b, best, start)
	}
}

// tracks are the tracker's tracks that radar had at the place of a report, moving
// as it says, and those that bore out the thread before.
func (c *Checker) tracks(th *thread, s *stamp) map[string]bool {
	o := map[string]bool{}
	for _, x := range c.states(s.t, s.lon, s.lat, 1500, wire.ParseKind(s.report.Domain)) {
		if math.Hypot(x.x.VE-s.ve, x.x.VN-s.vn) < max(3, 0.2*s.speed) {
			o[x.p.Track] = true
		}
	}
	for p := range th.support {
		if p.Path[len(p.Path)-1].T > s.t-900 && p.Path[0].T < s.t+900 {
			o[p.Track] = true
		}
	}
	return o
}

// hullOf names the size that a report states; empty if it states none.
func hullOf(r *feed.Report) string {
	if r.Length <= 0 || r.Beam <= 0 {
		return ""
	}
	return fmt.Sprintf("%s %g x %g", r.Type, r.Length, r.Beam)
}

// sameHull says that two reports state the very same length and width.
func sameHull(a, b *feed.Report) bool {
	return a.Length > 0 && a.Beam > 0 && a.Length == b.Length && a.Beam == b.Beam && a.Type == b.Type
}

// otherSize says that two reports state sizes that one thing cannot have.
func otherSize(a, b *feed.Report) bool {
	return a.Length > 0 && b.Length > 0 && math.Abs(a.Length-b.Length) > 0.25*max(a.Length, b.Length)
}

// merge holds that thread b is thread a under a new address.
func (c *Checker) merge(b, a *thread, start *stamp) {
	from, to := c.stream(b.key), c.stream(a.key)
	if from == to {
		return
	}
	b.mergedInto = a.key
	c.alias[from] = to
	c.into[to] = append(append(c.into[to], from), c.into[from]...)
	c.merges = append(c.merges, [2]string{from, to})
	src := c.source(feed.SelfReports, b.key)
	c.learn(src, onIdentity, 3)
	old := a.address
	kind := feed.IDChange
	if b.address != b.key { // it takes an address that another still sends
		kind = feed.CopiedID
	}
	f := c.conclude(kind, src, 0.9, func(f *feed.Finding) {
		f.Other = old
		f.Detail = fmt.Sprintf("goes on where %s stopped: the same thing under another address", old)
		if kind == feed.CopiedID {
			f.Detail = fmt.Sprintf("what reported as %s now sends the address of another", old)
		}
		f.Since = start.report.Collected
		f.Lon, f.Lat = round(start.lon, 5), round(start.lat, 5)
		f.Files = []string{start.report.ID}
	})
	f.stream = to
	// What was learned of the old goes on with the new.
	o := c.source(feed.SelfReports, a.key)
	for claim := range claimCount {
		if claim != onIdentity && o.b[claim].N > src.b[claim].N {
			src.b[claim] = o.b[claim]
		}
	}
	for p, w := range b.support {
		a.support[p] = max(a.support[p], w)
		a.changed = true
	}
	for p, n := range b.matches {
		if a.matches == nil {
			a.matches = map[*Piece]int{}
		}
		a.matches[p] += n
		if h := c.best[p]; h.th == b || h.th == a || a.matches[p] > h.n {
			c.best[p] = holder{a, a.matches[p]}
		}
	}
}

// statedKind is what a report says of the kind of its sender, and of its size.
// Here a claim is judged, not used: one who states a kind is taken to mean it,
// but for one time in a hundred.
func statedKind(r *feed.Report) (kind, size Evidence) {
	if ids, ok := stated[r.Type]; ok {
		var g []feed.Guess
		for _, id := range ids {
			g = append(g, feed.Guess{Name: id, Prob: 1 / float64(len(ids))})
		}
		kind = GuessEvidence(g, 0.01)
	} else if id := classNamed(r.Type); id != "" {
		kind = GuessEvidence([]feed.Guess{{Name: id, Prob: 1}}, 0.01)
	}
	if r.Length > 0 {
		size = SizeEvidence(r.Length, 0.05*r.Length+1, 0.01)
	}
	return
}

// judgeKinds holds what each thread says it is against what radar measured of
// the things that went with its places.
func (c *Checker) judgeKinds() {
	for _, key := range sortedKeys(c.byKey) {
		th := c.byKey[key]
		if !th.changed || th.mergedInto != "" {
			continue
		}
		th.changed = false
		last := th.stamps[len(th.stamps)-1].report
		kind, size := statedKind(last)
		if kind == nil && size == nil {
			continue
		}
		claim := NewEvidence()
		for _, e := range []Evidence{kind, size} {
			if e != nil {
				claim.Add(e, 1)
			}
		}
		pieces := make([]*Piece, 0, len(th.support))
		for p := range th.support {
			pieces = append(pieces, p)
		}
		slices.SortFunc(pieces, func(a, b *Piece) int { return strings.Compare(a.ID, b.ID) })
		if len(pieces) > 40 {
			pieces = pieces[len(pieces)-40:]
		}
		radar, held, looks := NewEvidence(), 0, 0
		for _, p := range pieces {
			// What bears out another more often is taken for that one: a small
			// boat beside a ship must not be measured by the ship.
			if h, ok := c.another(p, th); ok && h.n > th.matches[p] {
				continue
			}
			if p.Ev == nil || len(p.Sides) == 0 {
				continue
			}
			radar.Add(p.Looks, 1)
			radar.Add(SpeedEvidence(p.Speed, 1), 0.2)
			held++
			for _, side := range p.Sides {
				looks += side.N
			}
		}
		if held == 0 {
			continue
		}
		radar.Scale(effective(float64(held), 0.3) / float64(held))
		prior := logPrior
		// A false kind may go with a true size, and the other way about: each
		// part of the claim is held against radar, and the worst of them counts.
		worst := Same(radar, claim, prior)
		for _, part := range []Evidence{kind, size} {
			if part != nil {
				worst = min(worst, Same(radar, part, prior))
			}
		}
		self := 0.0
		if kind != nil && size != nil {
			self = min(0, Same(kind, size, prior))
		}
		src := c.source(feed.SelfReports, th.key)
		was := src.b[onClass].unsound()
		src.b[onClass].L = clamp(c.prior(feed.SelfReports, onClass)-worst-0.5*self, leastL, mostL)
		src.b[onClass].N = float64(looks) + 1
		p := src.b[onClass].unsound()
		if math.Abs(p-was) > 0.1 {
			c.newClass = append(c.newClass, c.stream(th.key))
		}
		switch {
		case p > 0.8 && (looks >= 3 || self < -4):
			b := radar.Beliefs(prior)
			f := c.conclude(feed.FalseType, src, p, func(f *feed.Finding) {
				f.Detail = fmt.Sprintf("says it is %s, but radar sees something like %s, about %.0f m long", describe(last), likeliest(b), b.Length)
				f.Files = []string{last.ID}
				f.Lon, f.Lat = round(last.Position.Lon, 5), round(last.Position.Lat, 5)
				if f.Since.IsZero() {
					f.Since = last.Collected
				}
			})
			f.stream = th.key
		case p < 0.5:
			c.withdraw(feed.FalseType, src, p)
		}
	}
}

// Scale multiplies all of the evidence.
func (e Evidence) Scale(w float64) {
	for i := range e {
		e[i] *= w
	}
}

func describe(r *feed.Report) string {
	o := r.Type
	if o == "" {
		o = "something"
	}
	if r.Length > 0 {
		o = fmt.Sprintf("%s of %.0f m", o, r.Length)
	}
	return o
}

func likeliest(b Beliefs) string {
	best := 0
	for i := range b.Class {
		if b.Class[i] > b.Class[best] {
			best = i
		}
	}
	return "a " + strings.ToLower(Classes[best].Title)
}

// reported finds what a report of a sound source says at a place and time, if
// only one sender was about: where there are several, which of them was in the
// picture is a guess.
func (c *Checker) reported(t, lon, lat, sigma float64) *feed.Report {
	k := spotOf(t, pieceAge, lon, lat)
	var best *feed.Report
	nearest := 60 + 2*sigma
	about := map[string]bool{}
	for dt := int32(-3); dt <= 3; dt++ {
		for dx := int32(-1); dx <= 1; dx++ {
			for dy := int32(-1); dy <= 1; dy++ {
				for _, s := range c.stamps[spot{k.t + dt, k.x + dx, k.y + dy}] {
					d := math.Abs(s.t - t)
					if d > 600 || s.speed > 3 && d > 120 {
						continue
					}
					x, y := geo.Step(s.lon, s.lat, s.ve*(t-s.t), s.vn*(t-s.t))
					if geo.Distance(x, y, lon, lat) < 150+3*sigma {
						about[s.thread.address] = true
					}
					if r := geo.Distance(x, y, lon, lat); r < nearest {
						src := c.sources[feed.SelfReports+"/"+s.thread.key]
						if src != nil && (src.b[onPosition].unsound() > 0.3 || src.b[onClass].unsound() > 0.3) {
							continue
						}
						best, nearest = s.report, r
					}
				}
			}
		}
	}
	if len(about) > 1 {
		return nil
	}
	return best
}

// calibration counts how often a classifier that is sure is right.
type calibration struct {
	N    float64   `json:"judged"`
	Hits float64   `json:"right"`
	Said []float32 `json:"said"` // how sure it was, of the last that were judged
	mean float64
}

// add counts one word that was judged: right is 1 if it was right, 0 if not,
// and in between if the reference itself was not sure.
func (q *calibration) add(p, right float64) {
	const most = 300
	q.Said = append(q.Said, float32(p))
	if len(q.Said) > most {
		q.Said = q.Said[len(q.Said)-most:]
	}
	q.N++
	q.Hits += right
	if q.N > most { // the old weighs less
		q.Hits *= most / q.N
		q.N = most
	}
	q.mean = 0
}

func (q *calibration) said() float64 {
	if q.mean == 0 && len(q.Said) > 0 {
		for _, p := range q.Said {
			q.mean += float64(p)
		}
		q.mean /= float64(len(q.Said))
	}
	return q.mean
}

// accuracy is the share of its words that were right, with a little doubt while
// there are few.
func (q *calibration) accuracy() float64 { return (q.Hits + 1.8) / (q.N + 2) }

// trust is how far its sureness can be taken: 1 if it is right as often as it
// says.
func (q *calibration) trust() float64 {
	if q.N < 5 || q.said() == 0 {
		return 0.9
	}
	return clamp(q.accuracy()/q.said(), 0, 1)
}

func (q *calibration) overconfident() bool {
	if q.N < 20 {
		return false
	}
	a := q.accuracy()
	// The references are not all right themselves, so a small gap is left be.
	return q.said()-a > max(0.15, 2*math.Sqrt(a*(1-a)/q.N))
}

// temper is the power of the stated probabilities that makes the classifier as
// sure as it has been right.
func (q *calibration) temper() float64 {
	want := q.accuracy()
	lo, hi := 0.05, 1.0
	for range 30 {
		k := (lo + hi) / 2
		m := 0.0
		for _, v := range q.Said {
			p := clamp(float64(v), 0.01, 0.99)
			a := math.Pow(p, k)
			m += a / (a + math.Pow(1-p, k))
		}
		if m/float64(len(q.Said)) > want {
			hi = k
		} else {
			lo = k
		}
	}
	return (lo + hi) / 2
}

func (c *Checker) calibration(feedName, sensor string) *calibration {
	k := feedName + "/" + sensor
	q := c.classifiers[k]
	if q == nil {
		q = &calibration{}
		c.classifiers[k] = q
	}
	return q
}

// classifierTrust is the trust of a feed of classifications, over its sensors.
func (c *Checker) classifierTrust(feedName string) (trust, n float64) {
	sum := 0.0
	for _, k := range sortedKeys(c.classifiers) {
		if f, _, _ := strings.Cut(k, "/"); f != feedName {
			continue
		}
		q := c.classifiers[k]
		sum += q.trust() * q.N
		n += q.N
	}
	if n == 0 {
		return 0.9, 0
	}
	return sum / n, n
}

// Judgment is how one word of a classifier was judged, and by what.
type Judgment struct {
	ID     string  `json:"id"` // of the classification or the interception
	Feed   string  `json:"feed"`
	Sensor string  `json:"sensor"`
	Said   string  `json:"said"` // its likeliest answer
	Prob   float64 `json:"prob"` // and how sure it was of it
	Right  float64 `json:"right"`
	By     string  `json:"by"` // what it was held against: radar, report or both
}

// Judgments lists the latest words of the classifiers that were judged, oldest
// first, so that a study can hold the judging itself against the truth.
func (c *Checker) Judgments() []Judgment { return slices.Clone(c.verdicts) }

func (c *Checker) judged(feedName, sensor, said string, p, right float64, by, id string, collected float64) {
	const most = 5000
	c.verdicts = append(c.verdicts, Judgment{ID: id, Feed: feedName, Sensor: sensor, Said: said, Prob: round(p, 3), Right: round(right, 3), By: by})
	if len(c.verdicts) > most {
		c.verdicts = slices.Delete(c.verdicts, 0, len(c.verdicts)-most)
	}
	q := c.calibration(feedName, sensor)
	q.add(p, right)
	s := &source{feed: feedName, name: sensor}
	switch {
	case q.overconfident():
		c.conclude(feed.Overconfident, s, clamp((q.said()-q.accuracy())*5, 0.5, 0.99), func(f *feed.Finding) {
			f.Detail = fmt.Sprintf("is %.0f %% sure on average, but is right %.0f %% of the time", 100*q.said(), 100*q.accuracy())
			f.Files = last(f.Files, id, 8)
			if f.Since.IsZero() {
				f.Since = clock(collected)
			}
		})
	case q.N >= 20:
		c.withdraw(feed.Overconfident, s, 0.3)
	}
}

// judgeImages holds what the classifier says against reports of sound sources at
// the same place and time, or against radar that is sure.
func (c *Checker) judgeImages(now float64) {
	var keep []*feed.Classified
	for _, x := range c.images {
		t := seconds(x.Collected)
		if t > now-judgeAfter {
			keep = append(keep, x)
			continue
		}
		if len(x.Classes) == 0 {
			continue
		}
		cov := x.Position.ENU()
		sigma := math.Sqrt((cov[0] + cov[3]) / 2)
		lon, lat := x.Position.Lon, x.Position.Lat
		if de, dn, ok := c.shiftOf(feed.Classification, x.Sensor); ok {
			lon, lat = geo.Step(lon, lat, -de, -dn)
		}
		var res []residual
		states := c.states(t, lon, lat, 2000, wire.Unknown)
		for _, s := range states {
			e, n := geo.Offset(s.x.Lon, s.x.Lat, x.Position.Lon, x.Position.Lat)
			v := (s.x.P[0][0]+s.x.P[1][1])/2 + sigma*sigma + 20*20
			if math.Hypot(e, n) < 1000 && s.x.Speed() < 8 {
				res = append(res, residual{e, n, v})
			}
		}
		var ref []string
		by := "report"
		if r := c.reported(t, lon, lat, sigma); r != nil {
			if ids, ok := stated[r.Type]; ok {
				ref = ids
			} else if id := classNamed(r.Type); id != "" {
				ref = []string{id}
			}
			e, n := geo.Offset(r.Position.Lon, r.Position.Lat, x.Position.Lon, x.Position.Lat)
			rv := r.Position.ENU()
			res = append(res, residual{e, n, sigma*sigma + (rv[0]+rv[3])/2 + 10*10})
		}
		c.residuals(feed.Classification, x.Sensor, res)
		if ref == nil {
			by = "radar"
			for _, s := range states {
				if s.p.Looks == nil || geo.Distance(lon, lat, s.x.Lon, s.x.Lat) > 100+3*sigma {
					continue
				}
				b := s.p.Ev.Beliefs(logPrior)
				for i, p := range b.Class {
					if p > 0.8 && Classes[i].ID != Other {
						ref = []string{Classes[i].ID}
					}
				}
			}
		}
		if ref == nil {
			continue
		}
		right := 0.0
		if slices.Contains(ref, x.Classes[0].Name) {
			right = 1
		}
		c.judged(feed.Classification, x.Sensor, x.Classes[0].Name, x.Classes[0].Prob, right, by, x.ID, t)
	}
	c.images = keep
}

// judgeSignals holds what an interception says of the emitter against what radar
// and sound reports had near it: what carries a ship's radar is on the sea.
func (c *Checker) judgeSignals(now float64) {
	var keep []*feed.Signal
	for _, x := range c.intercepts {
		t := seconds(x.Collected)
		if t > now-judgeAfter {
			keep = append(keep, x)
			continue
		}
		if x.Position == nil || len(x.Emitters) == 0 {
			continue
		}
		cov := x.Position.ENU()
		sigma := math.Sqrt((cov[0] + cov[3]) / 2)
		if sigma > 3000 {
			continue
		}
		lon, lat := x.Position.Lon, x.Position.Lat
		if de, dn, ok := c.shiftOf(feed.Signals, x.Sensor); ok {
			lon, lat = geo.Step(lon, lat, -de, -dn)
		}
		want, known := platforms[x.Emitters[0].Name]
		var res []residual
		hit, any := false, false
		for _, s := range c.states(t, lon, lat, 3*sigma+3000, wire.Unknown) {
			d := geo.Distance(lon, lat, s.x.Lon, s.x.Lat)
			if known && s.p.Kind == want {
				e, n := geo.Offset(s.x.Lon, s.x.Lat, x.Position.Lon, x.Position.Lat)
				if math.Hypot(e, n) < offsetGate {
					res = append(res, residual{e, n, (s.x.P[0][0]+s.x.P[1][1])/2 + sigma*sigma + 100*100})
				}
			}
			if d < 3*sigma+500 {
				any = true
				hit = hit || s.p.Kind == want
			}
		}
		c.residuals(feed.Signals, x.Sensor, res)
		if known && any {
			right := 0.0
			if hit {
				right = 1
			}
			c.judged(feed.Signals, x.Sensor, x.Emitters[0].Name, x.Emitters[0].Prob, right, "radar", x.ID, t)
		}
	}
	c.intercepts = keep
}
