package lab

import (
	"context"
	"encoding"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/hotstate"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// The trade study puts features on the hot path in several ways, and measures
// each the same way: the tracker alone and with the fusion behind it, what it
// costs in the tracker's process, and what has to go over the network.

// Ways to put features on the hot path.
const (
	HotNone       = "none"       // (a) the fusion alone uses features
	HotState      = "state"      // (b) a state in each track, from the library file
	HotHints      = "hints"      // (c) the fusion sends class and size for each track after every round
	HotService    = "service"    // (d) the tracker asks the fusion for a score for each pair of track and detection
	HotAttributes = "attributes" // (e) RCS and length as more dimensions of the state, no library
)

// HotWays lists them in order.
var HotWays = []string{HotNone, HotState, HotHints, HotService, HotAttributes}

// Hot says how to run one of them.
type Hot struct {
	Way      string
	Learned  *fusion.Learned
	Libs     fusion.Libraries // that the hot path loads
	Tracking Tracking         // for none, state and attributes; Mode and Features are set here
}

// Cost is what features cost on the hot path.
type Cost struct {
	Way        string
	Detections int
	// Calls is how often features were asked: comparisons of a detection with a
	// track, looks taken into a state, and comparisons and joins of two tracks.
	Compares, Takes, Alikes, Joins int64
	// Seconds spent in those calls, in the tracker's process.
	Seconds float64
	// PerDetection is that in microseconds for each detection, and Pairs the
	// comparisons for each detection.
	PerDetection, Pairs float64
	// Handoff is the size in bytes of the state of a track at a handoff: median,
	// 95th percentile, most.
	Handoff [3]int
	// HintBytes is what the fusion sends after a round, for all tracks: mean and
	// most; HintTracks how many tracks have a hint on average.
	HintBytes  [2]float64
	HintTracks float64
	// Request is the median size of a request to a scoring service for one
	// detection, with its candidate tracks, and Response its answer.
	Request, Response int
	Library           string
}

// counted wraps Features to count and time what they are asked.
type counted struct {
	f      feedtracker.Features
	c      *costs
	states []feedtracker.FeatureState
}

type costs struct {
	compares, takes, alikes, joins, nanos atomic.Int64
}

func (c *counted) New() feedtracker.FeatureState {
	s := &countedState{c.f.New(), c.c}
	c.states = append(c.states, s.s)
	return s
}

func (c *counted) Library() string {
	if v, ok := c.f.(feedtracker.Versioned); ok {
		return v.Library()
	}
	return ""
}

type countedState struct {
	s feedtracker.FeatureState
	c *costs
}

func (c *costs) time(n *atomic.Int64, began time.Time) {
	n.Add(1)
	c.nanos.Add(int64(time.Since(began)))
}

func (s *countedState) Compare(d *feed.Detection, course, sigma float64) float64 {
	defer s.c.time(&s.c.compares, time.Now())
	return s.s.Compare(d, course, sigma)
}

func (s *countedState) Take(d *feed.Detection, course, sigma float64) {
	defer s.c.time(&s.c.takes, time.Now())
	s.s.Take(d, course, sigma)
}

func (s *countedState) Alike(o feedtracker.FeatureState) float64 {
	defer s.c.time(&s.c.alikes, time.Now())
	if b, ok := o.(*countedState); ok {
		o = b.s
	}
	return s.s.Alike(o)
}

func (s *countedState) Join(o feedtracker.FeatureState) {
	defer s.c.time(&s.c.joins, time.Now())
	if b, ok := o.(*countedState); ok {
		o = b.s
	}
	s.s.Join(o)
}

func (s *countedState) Say() ([]feed.Guess, float64, float64) { return s.s.Say() }

// Clone copies the state, for the branches of an MHT.
func (s *countedState) Clone() feedtracker.FeatureState {
	return &countedState{s.s.(interface {
		Clone() feedtracker.FeatureState
	}).Clone(), s.c}
}

// Run runs the tracker in one of the ways, with the fusion e behind it. For the
// hints and the service, both run side by side; otherwise the tracker runs
// first, as it would without the fusion. each is as for Fuse.
func (r *Recording) Run(ctx context.Context, e *fusion.Engine, h Hot, each func(now float64)) ([]feedtracker.Point, *Cost) {
	c := &costs{}
	cost := &Cost{Way: h.Way}
	for i := range r.Items {
		if r.Items[i].Detection != nil {
			cost.Detections++
		}
	}
	var pts []feedtracker.Point
	var states *counted
	switch h.Way {
	case HotHints, HotService:
		pts = r.together(ctx, e, h, c, cost, each)
	default:
		t := h.Tracking
		t.Mode = feedtracker.NoFeatures
		switch h.Way {
		case HotState:
			states = &counted{f: fusion.NewTrackFeatures(h.Learned, h.Libs), c: c}
		case HotAttributes:
			states = &counted{f: fusion.NewAttributes(), c: c}
		default:
			if hotstate.Has(h.Way) {
				f, err := hotstate.New(h.Way)
				if err != nil {
					panic(err)
				}
				states = &counted{f: f, c: c}
			}
		}
		if states != nil {
			t.Mode, t.Features = feedtracker.StateFeatures, states
			cost.Library = states.Library()
		}
		pts = r.Track(t)
		r.Fuse(ctx, e, pts, each)
	}
	cost.Compares, cost.Takes, cost.Alikes, cost.Joins = c.compares.Load(), c.takes.Load(), c.alikes.Load(), c.joins.Load()
	cost.Seconds = float64(c.nanos.Load()) / 1e9
	cost.PerDetection = cost.Seconds * 1e6 / float64(max(1, cost.Detections))
	cost.Pairs = float64(cost.Compares) / float64(max(1, cost.Detections))
	if states != nil {
		var sizes []int
		for _, s := range states.states {
			if p, ok := s.(encoding.BinaryMarshaler); ok {
				if b, err := p.MarshalBinary(); err == nil {
					sizes = append(sizes, len(b))
				}
			}
		}
		cost.Handoff = spread3(sizes)
	}
	return pts, cost
}

func spread3(v []int) [3]int {
	if len(v) == 0 {
		return [3]int{}
	}
	slices.Sort(v)
	return [3]int{v[len(v)/2], v[int(math.Min(float64(len(v)-1), 0.95*float64(len(v))))], v[len(v)-1]}
}

// together runs tracker and fusion side by side, for the ways where the
// tracker hears from the fusion.
func (r *Recording) together(ctx context.Context, e *fusion.Engine, h Hot, c *costs, cost *Cost, each func(now float64)) []feedtracker.Point {
	var score func(string, *feed.Detection, float64, float64) float64
	live := map[string]bool{} // tracks that the tracker has written and not dropped
	var rounds int
	var hintBytes, hintTracks float64
	switch h.Way {
	case HotService:
		e.Advise()
		// A request for one detection holds its ID, time, place, RCS and its sigma,
		// the geometry of the look and the profile, and for each candidate track
		// its ID, course and the sigma of that. The answer is one number each.
		asked := map[string][2]int{}
		score = func(track string, d *feed.Detection, course, sigma float64) float64 {
			a := asked[d.ID]
			asked[d.ID] = [2]int{len(d.HRR.Profile), a[1] + 1}
			return e.Score(track, d, course, sigma)
		}
		defer func() {
			var req, resp []int
			for _, a := range asked {
				req = append(req, 8+8+24+8+16+4*a[0]+16*a[1])
				resp = append(resp, 4*a[1])
			}
			cost.Request, cost.Response = spread3(req)[0], spread3(resp)[0]
		}()
	case HotHints:
		hs := fusion.NewHintScorer(h.Learned, h.Libs)
		score = hs.Score
		e.Told = func() {
			ids := make([]string, 0, len(live))
			for id := range live {
				ids = append(ids, id)
			}
			slices.Sort(ids)
			hints := e.Hints(ids)
			hs.Take(hints)
			rounds++
			n := 0.0
			for _, x := range hints {
				n += float64(x.Bytes())
			}
			hintBytes += n
			cost.HintBytes[1] = max(cost.HintBytes[1], n)
			hintTracks += float64(len(hints))
		}
	}
	scorer := func(track string, d *feed.Detection, course, sigma float64) float64 {
		defer c.time(&c.compares, time.Now())
		return score(track, d, course, sigma)
	}
	var tr engine
	if h.Tracking.Kind == MHT {
		m := h.Tracking.MHT
		m.Scorer = scorer
		if h.Tracking.PointEvery != 0 {
			m.PointEvery = h.Tracking.PointEvery
		}
		x, err := mht.New(m)
		if err != nil {
			panic(err)
		}
		tr = x
	} else {
		g := feedtracker.NewTracker()
		g.Use(feedtracker.NoFeatures, nil)
		g.Eager, g.Close, g.PointEvery = h.Tracking.Eager, h.Tracking.Close, h.Tracking.PointEvery
		g.Library = h.Libs.ID()
		g.Scorer = scorer
		tr = g
	}
	var out []feedtracker.Point
	keep := func(pts []feedtracker.Point) {
		for j := range pts {
			pts[j].Library = h.Libs.ID()
			if pts[j].Status == "dropped" {
				delete(live, pts[j].ID)
			} else {
				live[pts[j].ID] = true
			}
			e.Add(&pts[j].TrackPoint)
		}
		out = append(out, pts...)
	}
	for i := range r.Items {
		if ctx.Err() != nil {
			return out
		}
		if each != nil {
			each(float64(r.Items[i].Header().Available.UnixMilli()) / 1000)
		}
		if d := r.Items[i].Detection; d != nil {
			keep(tr.Add(d))
		}
		e.Add(r.Items[i].Value())
	}
	keep(tr.Finish())
	e.Round()
	if rounds > 0 {
		cost.HintBytes[0], cost.HintTracks = hintBytes/float64(rounds), hintTracks/float64(rounds)
	}
	cost.Library = h.Libs.ID()
	return out
}

// Changes counts how often the identity of an entity changes from one of its
// detections to the next: a swap if it goes to an identity that is mainly of
// another entity, a break if it goes to one that is mainly its own.
type Changes struct {
	Detections     int
	Swaps, Breaks  int
	Per1000        [2]float64 // swaps, breaks for each 1000 detections
	EntitiesSwap   int        // entities that had at least one swap
	EntitiesBroken int
}

// CountChanges compares identities with the truth, in the order of the recording.
func (r *Recording) CountChanges(identity map[string]string) Changes {
	pairs := r.Pairs(identity)
	count := map[string]map[string]int{}
	for _, p := range pairs {
		if p[0] == "" || p[1] == "" {
			continue
		}
		if count[p[1]] == nil {
			count[p[1]] = map[string]int{}
		}
		count[p[1]][p[0]]++
	}
	main := map[string]string{}
	for id, by := range count {
		best := ""
		for e, n := range by {
			if n > by[best] || n == by[best] && e < best {
				best = e
			}
		}
		main[id] = best
	}
	var c Changes
	last := map[string]string{}
	swapped, broken := map[string]bool{}, map[string]bool{}
	for _, p := range pairs {
		if p[0] == "" {
			continue
		}
		c.Detections++
		if p[1] == "" {
			continue
		}
		if was, ok := last[p[0]]; ok && was != p[1] {
			if main[p[1]] != p[0] {
				c.Swaps++
				swapped[p[0]] = true
			} else {
				c.Breaks++
				broken[p[0]] = true
			}
		}
		last[p[0]] = p[1]
	}
	n := float64(max(1, c.Detections)) / 1000
	c.Per1000 = [2]float64{float64(c.Swaps) / n, float64(c.Breaks) / n}
	c.EntitiesSwap, c.EntitiesBroken = len(swapped), len(broken)
	return c
}
