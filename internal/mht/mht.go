// Package mht is a track-oriented multiple hypothesis tracker for radar (MTI)
// detections: kinematic, low latency, and it puts out only its best
// hypothesis. It changes its mind as later detections come in, and says so in
// its points (feed.TrackPoint.Withdrawn).
//
// Each detection that no track can explain starts a track tree; the leaves of a
// tree are the histories of detections that it may have. Trees that compete for
// detections form a cluster, which keeps its best global hypotheses: at most one
// leaf of each tree and no detection twice (Reid 1979; Cox and Hingorani 1996,
// with Murty's k-best assignments; Blackman 2004 for the scores). A decision is
// final after some scans of its cluster or some seconds, whichever comes first
// (N-scan pruning). The filter, the domains and the view of a detection are
// those of the basic tracker (internal/feedtracker).
package mht

import (
	"flag"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Config holds the settings. Zero values mean the defaults of Default.
type Config struct {
	// Hypotheses is how many global hypotheses a cluster keeps.
	Hypotheses int
	// Depth is how many scans of its cluster a decision waits before it is
	// final, and DepthSeconds how long at most.
	Depth        int
	DepthSeconds float64
	// Ratio: a hypothesis less likely than this share of the best is dropped.
	Ratio float64
	// Wait is how many seconds after it was measured a look is used, so that
	// looks are taken in order of measurement. Detections that come later still
	// count, as a step back in time.
	Wait float64
	// Confirm is the score, as a log likelihood ratio against new things and
	// against false alarms, that a track needs with Hits detections to be put out.
	Confirm float64
	Hits    int
	// MaxTrees per cluster: a cluster that grows beyond decides at once.
	MaxTrees int
	// Misses weighs what a look that should have seen a track and did not says
	// against it: 1 in full, below 0 not at all (the default, chosen with the
	// fusion: held in full, misses make tracks take passing vehicles).
	Misses float64
	// PointEvery is how many seconds of one track pass between two points
	// without news; less than 0 means a point for every look.
	PointEvery float64

	// Scorer, if set, adds to the score of a detection for a track: a log
	// likelihood ratio from features alone (see feedtracker.Tracker.Scorer).
	Scorer func(track string, d *feed.Detection, course, sigma float64) float64
	// Features, if set, puts a feature state into every leaf. Its states must
	// implement Branching, as every branch needs a copy of its own.
	Features feedtracker.Features

	// Noise, if set, is the log likelihood ratio that a detection is of a target
	// rather than noise, from the detection alone, as a gate in front of the
	// tracker says (internal/gate). It adds to the score of every use of the
	// detection: taken by a track, or starting one. In this tracker a false alarm
	// is a tree that never confirms, so what it changes is which trees confirm,
	// and how soon; which track takes a detection it cannot change, as the ratio
	// is the same for every track.
	Noise func(d *feed.Detection) float64
	// Clutter multiplies the density of false alarms that was measured on the
	// base run (0: 1, as measured).
	Clutter float64
	// LearnClutter learns the density of false alarms of each search mode from
	// what the tracker itself calls false: detections that end in no confirmed
	// track. It starts from the density measured on the base run (times
	// Clutter), and forgets slowly (see clutter.go).
	LearnClutter bool
	// ClutterMap, with LearnClutter, also learns where false alarms come from:
	// in cells of about a kilometre, the share of detections that the tracker
	// called false, held against that of the whole search mode (clutter.go).
	ClutterMap bool
}

// Branching is a feature state that can be copied.
type Branching interface {
	feedtracker.FeatureState
	Clone() feedtracker.FeatureState
}

// Default is the configuration chosen on the base run (see docs/tracker).
func Default() Config {
	return Config{Hypotheses: 8, Depth: 3, DepthSeconds: 900, Ratio: 1e-4, Wait: 6, Confirm: 6, Hits: 3, MaxTrees: 60, Misses: -1, PointEvery: 15}
}

func (c Config) withDefaults() Config {
	d := Default()
	if c.Hypotheses <= 0 {
		c.Hypotheses = d.Hypotheses
	}
	if c.Depth <= 0 {
		c.Depth = d.Depth
	}
	if c.DepthSeconds <= 0 {
		c.DepthSeconds = d.DepthSeconds
	}
	if c.Ratio <= 0 || c.Ratio >= 1 {
		c.Ratio = d.Ratio
	}
	if c.Wait < 0 {
		c.Wait = 0
	}
	if c.Confirm == 0 {
		c.Confirm = d.Confirm
	}
	if c.Hits <= 0 {
		c.Hits = d.Hits
	}
	if c.MaxTrees <= 0 {
		c.MaxTrees = d.MaxTrees
	}
	if c.Misses == 0 {
		c.Misses = d.Misses
	}
	if c.PointEvery == 0 {
		c.PointEvery = d.PointEvery
	}
	if c.Clutter <= 0 {
		c.Clutter = 1
	}
	return c
}

// String names the settings that change the output, for tracker.json.
func (c Config) String() string {
	c = c.withDefaults()
	s := fmt.Sprintf("mht hypotheses=%d depth=%d depth_s=%g ratio=%g wait=%g confirm=%g hits=%d max_trees=%d misses=%g", c.Hypotheses, c.Depth, c.DepthSeconds, c.Ratio, c.Wait, c.Confirm, c.Hits, c.MaxTrees, c.Misses)
	if c.Features != nil {
		s += " features"
	}
	if c.Scorer != nil {
		s += " scorer"
	}
	if c.Noise != nil {
		s += " noise"
	}
	if c.Clutter != 1 {
		s += fmt.Sprintf(" clutter=%g", c.Clutter)
	}
	if c.LearnClutter {
		s += " learn_clutter"
	}
	if c.LearnClutter && c.ClutterMap {
		s += " clutter_map"
	}
	return s
}

const (
	sweepEvery = 5 // seconds
	dwellWait  = 2 // seconds after its last detection until a look counts as complete
	ageEvery   = 30
)

// Tracker is the MHT. It knows no other time than that of the files, so the
// same files give the same points whenever it runs. It is not safe for
// concurrent use.
type Tracker struct {
	cfg        Config
	prune      float64 // log of 1/Ratio
	now, first float64
	next       float64 // when to sweep next
	waiting    []*scan // looks that wait for the rest of themselves
	done       map[string]float64
	clusters   []*cluster
	nextID     int // of clusters
	seq        int // scans processed
	out        []feedtracker.Point
	clutter    *clutterLearner // if it is learned
	// Stats counts what happened, for measurements.
	Stats Stats
	// Trace, if set, hears why tracks give up detections.
	Trace func(string)
	// Sample, if set, hears what the tracker holds, every simulated minute.
	Sample func(Load)
}

// Stats counts what the tracker did.
type Stats struct {
	Detections, Scans int
	Late              int // detections that came after their look had been used
	Trees             int
	Withdrawn         int       // measurements withdrawn in points
	WithdrawnAge      []float64 // seconds between measurement and withdrawal
	MindDrops         int       // confirmed tracks dropped because they left the best hypothesis
	Again             int       // tracks that came back after such a drop, under a new id
	Decided           int       // clusters decided at once because they grew too large
	Points            int
	Hypotheses        [16]int // clusters after an update, by number of hypotheses
	Largest           int     // trees in the largest cluster
	nodes             int
	// Problems is the assignment problems ranked by Murty's method, one for
	// each hypothesis and look, and Assignments those solved to rank them:
	// the bulk of the work.
	Problems, Assignments int
	// Most is the most that the tracker held at once, of what Load counts: of
	// the samples every simulated minute if Sample is set, else zero.
	Most Load
}

// Load is what the tracker holds at one moment.
type Load struct {
	T          float64 // seconds since 1970
	Leaves     int     // histories that some hypothesis holds
	Trees      int
	Clusters   int
	Hypotheses int // of all clusters
	Largest    int // trees in the largest cluster
	// Clutter is the density of false alarms in use for each search mode, as
	// false alarms for each look.
	Clutter map[string]float64 `json:",omitempty"`
}

// New makes a tracker.
func New(c Config) (*Tracker, error) {
	c = c.withDefaults()
	if c.Features != nil {
		if _, ok := c.Features.New().(Branching); !ok {
			return nil, fmt.Errorf("mht: the feature states of %T can not be copied (Clone), which every branch needs", c.Features)
		}
	}
	tr := &Tracker{cfg: c, prune: -math.Log(c.Ratio), done: map[string]float64{}}
	if c.LearnClutter {
		tr.clutter = newClutterLearner(c.Clutter)
		if c.ClutterMap {
			tr.clutter.cells = map[cellKey]*clutterCell{}
		}
	}
	return tr, nil
}

// Clock is the availability of the newest file.
func (tr *Tracker) Clock() float64 { return tr.now }

func seconds(t time.Time) float64 { return float64(t.UnixMilli()) / 1000 }

// Add takes one decoded file and returns the points that fell due, in order.
// It uses radar detections only.
func (tr *Tracker) Add(v any) []feedtracker.Point {
	d, ok := v.(*feed.Detection)
	if !ok {
		return nil
	}
	tr.advance(seconds(d.Available))
	tr.Stats.Detections++
	key := d.Dwell + "|" + d.Mode
	if _, used := tr.done[key]; used {
		tr.Stats.Late++
		key += "|late"
	}
	i := slices.IndexFunc(tr.waiting, func(s *scan) bool { return s.key == key })
	if i < 0 {
		i = len(tr.waiting)
		tr.waiting = append(tr.waiting, &scan{key: key, t: seconds(d.Collected), mode: d.Mode, plat: d.Platform.Pos})
	}
	s := tr.waiting[i]
	s.t = min(s.t, seconds(d.Collected))
	s.dets, s.last = append(s.dets, &det{d: d}), tr.now
	tr.flush(tr.now)
	return tr.take()
}

// Finish uses what still waits.
func (tr *Tracker) Finish() []feedtracker.Point {
	tr.flush(math.Inf(1))
	for _, c := range tr.clusters {
		if !c.dead {
			tr.report(c)
		}
	}
	return tr.take()
}

func (tr *Tracker) take() []feedtracker.Point {
	o := tr.out
	tr.out = nil
	return o
}

// Count gives the tracks in the output, the tentative ones of the best
// hypotheses, and 0, as there are no still objects.
func (tr *Tracker) Count() (confirmed, tentative, still int) {
	for _, c := range tr.clusters {
		if c.dead || len(c.hyps) == 0 {
			continue
		}
		for i, t := range c.trees {
			if l := c.hyps[0].leaf(i); l != nil && !l.ended {
				if t.out.shown {
					confirmed++
				} else {
					tentative++
				}
			}
		}
	}
	return
}

func (tr *Tracker) advance(t float64) {
	if tr.next == 0 {
		tr.first, tr.next = t, math.Ceil(t/sweepEvery)*sweepEvery
	}
	for ; tr.next <= t; tr.next += sweepEvery {
		tr.now = max(tr.now, tr.next)
		tr.flush(tr.next)
		tr.sweep()
	}
	tr.now = max(tr.now, t)
}

// flush processes the looks that are complete by time t, in order of measurement.
func (tr *Tracker) flush(t float64) {
	var ready []*scan
	keep := tr.waiting[:0]
	for _, s := range tr.waiting {
		if t >= s.last+dwellWait && t >= s.t+tr.cfg.Wait || math.IsInf(t, 1) {
			ready = append(ready, s)
		} else {
			keep = append(keep, s)
		}
	}
	clear(tr.waiting[len(keep):])
	tr.waiting = keep
	slices.SortFunc(ready, func(a, b *scan) int {
		if a.t != b.t {
			if a.t < b.t {
				return -1
			}
			return 1
		}
		return strings.Compare(a.key, b.key)
	})
	for _, s := range ready {
		tr.done[strings.TrimSuffix(s.key, "|late")] = s.t
		tr.process(s)
	}
}

// sweep decides what is old enough, ends tracks and writes points that waited.
func (tr *Tracker) sweep() {
	age := math.Mod(tr.next, ageEvery) == 0
	for _, c := range tr.clusters {
		if c.dead {
			continue
		}
		changed := false
		if age {
			changed = tr.age(c)
		}
		for len(c.scans) > 0 && c.scans[0].t < tr.now-tr.cfg.DepthSeconds {
			tr.decide(c, 1)
			changed = true
		}
		list := []*cluster{c}
		if changed {
			list = tr.settle(c)
		}
		for _, c := range list {
			tr.report(c)
		}
	}
	if math.Mod(tr.next, 60) == 0 {
		if tr.Sample != nil {
			tr.sample()
		}
		keep := tr.clusters[:0]
		for _, c := range tr.clusters {
			if !c.dead {
				keep = append(keep, c)
			}
		}
		clear(tr.clusters[len(keep):])
		tr.clusters = keep
		for k, t := range tr.done {
			if t < tr.now-600 {
				delete(tr.done, k)
			}
		}
		if tr.clutter != nil && math.Mod(tr.next, 3600) == 0 {
			tr.clutter.prune(tr.now)
		}
	}
}

// Domains and what the radar tells of them. These are guesses, measured on the
// base run with its truth where said (see docs/tracker/README.md).
var (
	// mdv is the smallest speed towards the radar that each search mode detects,
	// as a tracker knows of its own radar.
	mdv = map[string]float64{"ground": 0.8, "maritime": 0.5, "air": 15}
	top = map[string]float64{"ground": 45, "maritime": 45, "air": 450}
	// clutter is false alarms for each look of a mode (base run: 0.030, 0.006
	// and 0.74), over the area that one look covers, taken as a circle of 15 km;
	// in the air also over 4 km of height, where they lie.
	clutter = map[string]float64{"ground": 0.03 / footprint, "maritime": 0.006 / footprint, "air": 0.74 / footprint / 4000}
	// pd is the chance of a detection of a thing in the middle of a look, and
	// view how fast it falls with the distance from the look's other detections
	// (base run: within 5 km of another detection of the look, 65 % of moving
	// vehicles and 72 % of moving ships were seen; within 10 km 53 and 63 %).
	pd   = map[string]float64{"ground": 0.75, "maritime": 0.8, "air": 0.9}
	view = 15e3
)

const footprint = math.Pi * 15e3 * 15e3

// falseDensity is the log density of false alarms where o was seen: over the
// place, and over the speed towards the radar, which is uniform between the
// smallest and the largest that the mode detects.
func (tr *Tracker) falseDensity(mode string, o *feedtracker.Observation) float64 {
	c, ok := clutter[mode]
	if !ok {
		c = clutter["ground"]
	}
	if tr.clutter != nil {
		c = tr.clutter.density(mode)
	} else if tr.cfg.Clutter != 1 {
		c *= tr.cfg.Clutter
	}
	l := math.Log(c)
	if o.Rows() > 3 { // the place and the speed towards the radar
		l -= math.Log(2 * (top[mode] - mdv[mode]))
	}
	return l
}

// seen is the chance that a look detected a thing at a leaf: smaller the
// farther the thing is from what the look did detect, and small if it moves
// across the line of sight, which the radar can not tell from clutter.
func seen(s *scan, e *feedtracker.Estimate, kind wire.Kind, dist float64) float64 {
	if (kind == wire.Air) != (s.mode == "air") || dist > 3*view {
		return 0
	}
	p := pd[s.mode] * math.Exp(-dist/view)
	m, sd := e.Radial(s.plat)
	v := mdv[s.mode]
	// The chance that |radial| > v for a normal speed.
	sd = max(sd, 0.1)
	inside := 0.5 * (math.Erf((v-m)/(sd*math.Sqrt2)) - math.Erf((-v-m)/(sd*math.Sqrt2)))
	return p * (1 - inside)
}

// near says quickly whether a leaf could have been within reach of a box at time s.
func (n *node) near(box [4]float64, s, reach float64) bool {
	r := reach + 5*n.sigma + math.Abs(s-n.est.T())*n.vmax
	east := 111e3 * math.Cos(n.lat*geo.Deg)
	return n.lon > box[0]-r/east && n.lon < box[2]+r/east && n.lat > box[1]-r/111e3 && n.lat < box[3]+r/111e3
}

// Flags registers the settings on a flag set, each name after prefix.
func (c *Config) Flags(fs *flag.FlagSet, prefix string) {
	d := Default()
	*c = d
	fs.IntVar(&c.Hypotheses, prefix+"hypotheses", d.Hypotheses, "MHT: global hypotheses that each cluster keeps")
	fs.IntVar(&c.Depth, prefix+"depth", d.Depth, "MHT: scans of a cluster after which a decision is final (N-scan pruning)")
	fs.Float64Var(&c.DepthSeconds, prefix+"depth-s", d.DepthSeconds, "MHT: seconds after which a decision is final at the latest")
	fs.Float64Var(&c.Ratio, prefix+"ratio", d.Ratio, "MHT: drop hypotheses less likely than this share of the best")
	fs.Float64Var(&c.Wait, prefix+"wait", d.Wait, "MHT: seconds after measurement that a look waits for late files")
	fs.Float64Var(&c.Confirm, prefix+"confirm", d.Confirm, "MHT: score (log likelihood ratio) to confirm a track")
	fs.IntVar(&c.MaxTrees, prefix+"max-trees", d.MaxTrees, "MHT: trees in a cluster beyond which it decides at once")
	fs.Float64Var(&c.Misses, prefix+"misses", d.Misses, "MHT: weight of looks that missed a track they should have seen, up to 1; below 0 for none (docs/tracker)")
}
