package fusion

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// How far a feed, or one source of it, can be believed is learned from how well
// what it says agrees with what radar sees. Radar is trusted most: a return
// comes off something that is there, and a thing cannot choose not to make one.
//
// A claim is only held against evidence that it had no part in. Places and kinds
// are held against the radar's pieces, which are made of detections alone, never
// against entities, which the claim itself helped to make.

// The claims whose trust is kept apart.
const (
	onPosition = iota
	onClass    // kind and size
	onIdentity
	claimCount
)

var claimNames = [claimCount]string{feed.ClaimPosition, feed.ClaimClass, feed.ClaimIdentity}

// belief is how sure the checker is that a source is unsound in one respect.
type belief struct {
	L float64 `json:"log_odds"`     // of being unsound
	N float64 `json:"observations"` // claims that were judged, less with time
	// Mark is the probability that it is unsound for what it was found to have
	// done, such as taking another address. Claims that agree afterwards do not
	// lower it; only what radar bears out does, see markFade.
	Mark float64 `json:"mark,omitempty"`
}

func (b *belief) unsound() float64 { return 1 - (1-1/(1+math.Exp(-b.L)))*(1-b.Mark) }

// mark adds what a source was found to do, with the probability that it did.
func (b *belief) mark(p float64) { b.Mark = 1 - (1-b.Mark)*(1-p) }

const (
	// changeMark is the mark that a change of address leaves on both addresses.
	changeMark = 0.9
	// markHalfLife is how long radar must hold a thing, from one of its reports
	// to the next on the same track, to halve a mark of identity: radar that
	// holds it ties the reports to one thing. Time without radar counts for
	// nothing, and a gap counts for an hour at most.
	markHalfLife = 24 * 3600.0
)

// source is what is known of one address, or of one sensor of a feed.
type source struct {
	feed, name string // such as self_reports and AIS:237012345
	b          [claimCount]belief
	entity     string // that it was last part of
}

func (s *source) key() string { return s.feed + "/" + s.name }

// TrustState is what was learned of feeds and sources, to start another run from.
type TrustState struct {
	Version int                            `json:"version"`
	Sources map[string]*[claimCount]belief `json:"sources"` // by feed/source
	// Visibility is the share of true claims, by domain, that radar has a track
	// for at the time.
	Visibility  [4]float64              `json:"radar_visibility"`
	SeenKinds   map[string]float64      `json:"radar_visibility_by_kind,omitempty"` // by domain and stated kind
	Classifiers map[string]*calibration `json:"classifiers,omitempty"`              // by feed/sensor
	Radar       *registration           `json:"radar_registration,omitempty"`
	ImageShifts map[string]*shiftStats  `json:"image_shifts,omitempty"` // by classifier
	// Retired holds the sum of unsound shares and the number of sources, by feed
	// and claim, of the sources that are no longer kept one by one.
	Retired map[string][2]float64 `json:"retired,omitempty"`
}

const trustVersion = 1

// priorUnsound is the share of sources that are taken to be unsound before any
// was judged, and priorWeight how many sources that judgement counts as.
const (
	priorUnsound = 0.05
	priorWeight  = 20.0
)

// share is the share of the sources of a feed that are unsound in a claim, as
// far as it was judged.
func (c *Checker) share(feedName string, claim int) (p, n float64) {
	p, n = priorUnsound*priorWeight, priorWeight
	if r, ok := c.retired[feedName+"/"+claimNames[claim]]; ok {
		p, n = p+r[0], n+r[1]
	}
	if feedName == feed.SelfReports && claim == onIdentity {
		// A thing that took another address counts once, by the worst of its
		// addresses.
		worst := map[string]float64{}
		for _, k := range sortedKeys(c.sources) {
			s := c.sources[k]
			if b := &s.b[claim]; s.feed == feedName && (b.N >= 2 || b.Mark > 0) {
				key := c.stream(s.name)
				worst[key] = max(worst[key], b.unsound())
			}
		}
		for _, k := range sortedKeys(worst) {
			p, n = p+worst[k], n+1
		}
		return p / n, n - priorWeight
	}
	for _, k := range sortedKeys(c.sources) {
		s := c.sources[k]
		if s.feed == feedName && s.b[claim].N >= 2 {
			p, n = p+s.b[claim].unsound(), n+1
		}
	}
	return p / n, n - priorWeight
}

// priors are the log odds that a source of the feed is unsound before anything
// is known of it. They move with what was learned of the others, but not so far
// that one bad feed condemns each new source.
func (c *Checker) prior(feedName string, claim int) float64 {
	p := c.shares[feedName+"/"+claimNames[claim]]
	if p == 0 {
		p = priorUnsound
	}
	p = clamp(p, 0.02, 0.3)
	return math.Log(p / (1 - p))
}

func (c *Checker) source(feedName, name string) *source {
	k := feedName + "/" + name
	s := c.sources[k]
	if s == nil {
		s = &source{feed: feedName, name: name}
		for i := range claimCount {
			s.b[i].L = c.prior(feedName, i)
		}
		c.sources[k] = s
	}
	return s
}

const (
	leastL, mostL = -6.0, 8.0
	// remember is how much of what was learned of a source remains after each new
	// claim, so that one that stops lying is believed again in time.
	remember = 0.97
)

// learn takes the evidence of one claim on a source: the log likelihood ratio
// that it is unsound.
func (c *Checker) learn(s *source, claim int, evidence float64) {
	b := &s.b[claim]
	p := c.prior(s.feed, claim)
	b.L = clamp(p+remember*(b.L-p)+evidence, leastL, mostL)
	b.N = remember*b.N + 1
}

// Unsound is the probability that a source cannot be believed in a claim.
func (c *Checker) unsound(feedName, name string, claim int) float64 {
	if s := c.sources[feedName+"/"+name]; s != nil {
		return s.b[claim].unsound()
	}
	return 0
}

// finding is what the checker concluded, and what of it has been told.
type finding struct {
	feed.Finding
	key    string  // kind and source
	born   float64 // when it was first concluded
	told   feed.Finding
	stream string // the stream in the graph that it is about, if any
}

// conclude states a finding, or changes the one that there is.
func (c *Checker) conclude(kind string, s *source, prob float64, set func(f *feed.Finding)) *finding {
	k := kind + " " + s.key()
	f := c.findings[k]
	if f == nil {
		c.seq++
		f = &finding{key: k, born: c.now, Finding: feed.Finding{ID: fmt.Sprintf("fnd-%06d", c.seq), Kind: kind, Feed: s.feed, Source: bare(s.name)}}
		c.findings[k] = f
	}
	f.Prob, f.Withdrawn = round(prob, 3), false
	set(&f.Finding)
	return f
}

// withdraw says that a finding is no longer believed, if there is one.
func (c *Checker) withdraw(kind string, s *source, prob float64) {
	if f := c.findings[kind+" "+s.key()]; f != nil && !f.Withdrawn {
		f.Withdrawn, f.Prob = true, round(prob, 3)
	}
}

// News gives the findings that are new or changed since it was last asked, each
// with its next version number. entity says which entity a stream is part of.
func (c *Checker) News(now float64, entity func(stream string) string) []feed.Finding {
	var o []feed.Finding
	for _, k := range sortedKeys(c.findings) {
		f := c.findings[k]
		if f.stream != "" {
			if e := entity(c.stream(f.stream)); e != "" {
				f.Entity = e
			}
		}
		was := &f.told
		if was.Version > 0 && was.Withdrawn == f.Withdrawn && math.Abs(was.Prob-f.Prob) < 0.1 && was.Other == f.Other && was.Entity == f.Entity {
			continue
		}
		f.Version, f.Issued = was.Version+1, clock(now)
		f.told = f.Finding
		o = append(o, f.Finding)
	}
	return o
}

// Born is when a finding was first concluded, by its ID, in seconds.
func (c *Checker) Born() map[string]float64 {
	o := map[string]float64{}
	for _, f := range c.findings {
		o[f.ID] = f.born
	}
	return o
}

// Offsets lists the constant errors that were estimated.
func (c *Checker) Offsets() []feed.Offset { return c.offsetList() }

// Classifiers says of each classifier, by feed and sensor, how sure it says it
// is, how often it is right, and how many of its words were judged.
func (c *Checker) Classifiers() map[string][3]float64 {
	o := map[string][3]float64{}
	for k, q := range c.classifiers {
		o[k] = [3]float64{q.said(), q.accuracy(), q.N}
	}
	return o
}

// Findings lists all that was concluded, as it stands.
func (c *Checker) Findings() []feed.Finding {
	var o []feed.Finding
	for _, k := range sortedKeys(c.findings) {
		o = append(o, c.findings[k].Finding)
	}
	slices.SortFunc(o, func(a, b feed.Finding) int { return strings.Compare(a.ID, b.ID) })
	return o
}

// Warnings are the kinds of finding about what an entity says of itself, by the
// stream of the graph that holds its reports.
func (c *Checker) Warnings(stream string) []string {
	var o []string
	held := func(kind, name string) bool {
		f := c.findings[kind+" "+feed.SelfReports+"/"+name]
		return f != nil && !f.Withdrawn
	}
	names := append([]string{stream}, c.into[stream]...)
	for _, kind := range []string{feed.FalsePosition, feed.CopiedID, feed.IDChange, feed.FalseType} {
		// Which of two holds an address that both send cannot be told.
		if slices.ContainsFunc(names, func(n string) bool { return held(kind, n) }) || kind == feed.CopiedID && held(kind, bare(stream)) {
			o = append(o, kind)
		}
	}
	return o
}

// doubt is the probability that what a stream says in a claim cannot be
// believed, over all the addresses that it has had.
func (c *Checker) doubt(stream string, claim int) float64 {
	p := c.unsound(feed.SelfReports, stream, claim)
	for _, n := range c.into[stream] {
		p = max(p, c.unsound(feed.SelfReports, n, claim))
	}
	return p
}

// bare leaves out the number that tells two holders of one address apart.
func bare(name string) string {
	if i := strings.IndexByte(name, '#'); i >= 0 {
		return name[:i]
	}
	return name
}

// TrustFile says what is believed now, for people and the map.
func (c *Checker) TrustFile(now float64) feed.TrustFile {
	o := feed.TrustFile{Updated: clock(now), Feeds: []feed.Trust{}, Sources: []feed.Trust{}, Offsets: []feed.Offset{}, History: c.history, SourceHistory: c.sourceHistory}
	if o.History == nil {
		o.History = []feed.TrustAt{}
	}
	o.Feeds = append(o.Feeds, feed.Trust{Feed: feed.MTI, Claim: feed.ClaimPosition, Trust: radarTrust, N: float64(c.detections)})
	for _, f := range []struct {
		feed  string
		claim int
	}{{feed.SelfReports, onPosition}, {feed.SelfReports, onClass}, {feed.SelfReports, onIdentity}} {
		p, n := c.share(f.feed, f.claim)
		o.Feeds = append(o.Feeds, feed.Trust{Feed: f.feed, Claim: claimNames[f.claim], Trust: round(1-p, 3), N: n})
	}
	for _, f := range []string{feed.Classification, feed.Signals} {
		t, n := c.classifierTrust(f)
		o.Feeds = append(o.Feeds, feed.Trust{Feed: f, Claim: feed.ClaimClass, Trust: round(t, 3), N: n})
	}
	// Sources that are doubted, and the classifiers.
	type worth struct {
		t feed.Trust
		p float64
	}
	var list []worth
	for _, k := range sortedKeys(c.sources) {
		s := c.sources[k]
		for i := range claimCount {
			if p := s.b[i].unsound(); s.b[i].N >= 2 && p > 0.3 {
				list = append(list, worth{feed.Trust{Feed: s.feed, Source: bare(s.name), Claim: claimNames[i], Trust: round(1-p, 3), N: round(s.b[i].N, 1), Entity: s.entity}, p})
			}
		}
	}
	slices.SortStableFunc(list, func(a, b worth) int {
		switch {
		case a.p > b.p:
			return -1
		case a.p < b.p:
			return 1
		}
		return 0
	})
	for i := range min(len(list), 100) {
		o.Sources = append(o.Sources, list[i].t)
	}
	for _, k := range sortedKeys(c.classifiers) {
		q := c.classifiers[k]
		if q.N < 5 {
			continue
		}
		feedName, sensor, _ := strings.Cut(k, "/")
		o.Sources = append(o.Sources, feed.Trust{Feed: feedName, Source: sensor, Claim: feed.ClaimClass, Trust: round(q.trust(), 3), N: round(q.N, 1)})
	}
	o.Offsets = c.offsetList()
	return o
}

// snapshot notes the trust of the feeds, to show how it was learned.
func (c *Checker) snapshot(now float64) {
	t := clock(now)
	f := c.TrustFile(now)
	for _, x := range f.Feeds {
		c.history = append(c.history, feed.TrustAt{T: t, Feed: x.Feed, Claim: x.Claim, Trust: x.Trust, N: x.N})
	}
	for _, x := range f.Sources {
		if x.Trust < 0.5 && len(c.sourceHistory) < 5000 && x.Feed == feed.SelfReports {
			c.sourceHistory = append(c.sourceHistory, feed.TrustAt{T: t, Feed: x.Feed, Source: x.Source, Claim: x.Claim, Trust: x.Trust, N: x.N})
		}
	}
	// A long run keeps half of what is old, again and again.
	const most = 3000
	if len(c.history) > most {
		var o []feed.TrustAt
		last := c.history[len(c.history)-1].T
		for i, x := range c.history {
			if last.Sub(x.T).Hours() < 6 || (i/6)%2 == 0 {
				o = append(o, x)
			}
		}
		c.history = o
	}
}

// State is what was learned, for another run to start from. Sources of which
// little is known are left out, and only the rest of the doubted ones is kept.
func (c *Checker) State() *TrustState {
	s := &TrustState{Version: trustVersion, Sources: map[string]*[claimCount]belief{}, Visibility: c.visibility,
		SeenKinds: c.seenKinds, Classifiers: c.classifiers, Radar: c.radar.reg, Retired: map[string][2]float64{}, ImageShifts: c.shifts}
	for k, v := range c.retired {
		s.Retired[k] = v
	}
	// Keep the sources one by one that there is something to say of; the rest
	// becomes a sum for the share of each feed.
	const most = 5000
	var keys []string
	for _, k := range sortedKeys(c.sources) {
		x := c.sources[k]
		if x.b[onPosition].N+x.b[onClass].N+x.b[onIdentity].N >= 1 {
			keys = append(keys, k)
		}
	}
	doubt := func(k string) float64 {
		x := c.sources[k]
		return max(x.b[onPosition].unsound(), x.b[onClass].unsound(), x.b[onIdentity].unsound())
	}
	slices.SortStableFunc(keys, func(a, b string) int {
		switch x, y := doubt(a), doubt(b); {
		case x > y:
			return -1
		case x < y:
			return 1
		}
		return 0
	})
	for i, k := range keys {
		x := c.sources[k]
		if i < most {
			b := x.b
			s.Sources[k] = &b
			continue
		}
		for claim := range claimCount {
			if x.b[claim].N >= 2 {
				n := x.feed + "/" + claimNames[claim]
				v := s.Retired[n]
				s.Retired[n] = [2]float64{v[0] + x.b[claim].unsound(), v[1] + 1}
			}
		}
	}
	return s
}

// load takes over what was learned before.
func (c *Checker) load(s *TrustState) {
	if s == nil || s.Version != trustVersion {
		return
	}
	for k, v := range s.Retired {
		c.retired[k] = v
	}
	for d := range 4 {
		if s.Visibility[d] > 0 {
			c.visibility[d] = clamp(s.Visibility[d], leastSeen, mostSeen)
		}
	}
	for k, v := range s.SeenKinds {
		c.seenKinds[k] = clamp(v, leastSeen, mostSeen)
	}
	for k, v := range s.Classifiers {
		x := *v
		x.Said = slices.Clone(v.Said)
		c.classifiers[k] = &x
	}
	if s.Radar != nil {
		c.radar.reg = s.Radar.copy()
	}
	for k, v := range s.ImageShifts {
		x := *v
		c.shifts[k] = &x
	}
	// The sources of before count towards the shares of their feeds at once.
	for _, k := range sortedKeys(s.Sources) {
		feedName, name, _ := strings.Cut(k, "/")
		b := *s.Sources[k]
		c.sources[k] = &source{feed: feedName, name: name, b: b}
	}
	c.reshare()
}

// reshare brings the shares of unsound sources up to date.
func (c *Checker) reshare() {
	for claim := range claimCount {
		p, _ := c.share(feed.SelfReports, claim)
		c.shares[feed.SelfReports+"/"+claimNames[claim]] = p
	}
}
