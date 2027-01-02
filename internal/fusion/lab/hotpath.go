package lab

import (
	"fmt"
	"maps"
	"math"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/gate"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// The hot path study: a gate in front of the MHT drops or weighs noise, and
// the MHT alone (no fusion) is measured for quality against the truth, for
// what it holds (load), for the CPU time that each detection costs in the gate
// and in the tracker, and for the latency that one core serving the detections
// in order of arrival would give (docs/hotpath/NOISE.md).

// HotFeatures are the ways to put features into the state of the MHT's
// tracks for the hot path study, by name. nil is none.
var HotFeatures = map[string]func() feedtracker.Features{
	"none":       nil,
	"attributes": func() feedtracker.Features { return fusion.NewAttributes() },
}

// HotPath says how to run the study once.
type HotPath struct {
	Name     string
	MHT      mht.Config
	Gate     *gate.Gate // nil: none
	Features string     // one of HotFeatures
	// Budget stops the replay after so much time on the clock of the wall, if
	// not zero: a run that takes much longer than the data is a result too.
	Budget time.Duration
	// Window is the length in seconds of the windows over which the share of
	// tracked entities is counted (600 if zero).
	Window float64
}

// Spread sums up many numbers.
type Spread struct {
	N                  int
	Mean               float64
	P50, P95, P99, Max float64
}

func spreadOf(v []float64) Spread {
	s := Spread{N: len(v)}
	if len(v) == 0 {
		return s
	}
	v = slices.Clone(v)
	slices.Sort(v)
	for _, x := range v {
		s.Mean += x
	}
	s.Mean /= float64(len(v))
	q := func(p float64) float64 { return v[min(len(v)-1, int(p*float64(len(v))))] }
	s.P50, s.P95, s.P99, s.Max = q(0.5), q(0.95), q(0.99), v[len(v)-1]
	return s
}

// GateCount is what the gate did with the detections of one kind.
type GateCount struct {
	Seen, Dropped int
	MeanProb      float64
	MeanLLR       float64 // given to the tracker, of those kept
}

// HotPathResult is what one run gives.
type HotPathResult struct {
	Name     string
	Gate     string
	Features string
	MHT      string
	Inject   *Injected `json:",omitempty"`
	// Finished is false if the budget ran out; then Minutes says how far it got.
	Finished bool
	Minutes  float64
	Seconds  float64 // on the clock of the wall
	// Detections of the replay, true and noise.
	Detections, True, Noise int
	// Gate: by kind (true, or the note of the noise), and the AUC of its
	// probability, noise against true (0.5 is chance).
	ByKind map[string]*GateCount
	AUC    float64
	// TrueLost are true detections that the gate dropped; NoiseKept the noise
	// that it let through.
	TrueLost, NoiseKept int
	Quality             HotQuality
	Load                HotLoad
	CPU                 HotCPU
	Queue               Queue
	// Points are what the tracker wrote.
	Points []feedtracker.Point `json:"-"`
}

// HotQuality is the tracker's output held against the truth.
type HotQuality struct {
	Identity Identity
	Changes  Changes
	// Tracked is the share of true entities seen in a window (of Window seconds)
	// of which a track named a detection in that window: the mean, and for each
	// window.
	Tracked       float64
	TrackedSeries []float64
	// Tracks is the number of tracks in the output; NoiseTracks those of which
	// most detections that they ever named were noise, and NoiseTrackSeconds the
	// time from their first point to their last, summed.
	Tracks, NoiseTracks int
	NoiseTrackSeconds   float64
	// NoiseNamed is the noise detections named by a track at any time, and
	// NoiseHeld those that a track still holds at the end.
	NoiseNamed, NoiseHeld int
	// TrueNamed, likewise, of the true detections kept by the gate.
	TrueNamed int
	// By the kind of noise: detections named by a track, and tracks of noise
	// by their most common kind.
	NamedByKind, TracksByKind map[string]int
}

// HotLoad is what the MHT did and held.
type HotLoad struct {
	Scans, Trees, Problems, Assignments, Decided, Points, Withdrawn, MindDrops int
	// Largest is the trees of the largest cluster ever; Most what the tracker
	// held at most at a sample; Samples one a simulated minute.
	Largest int
	Most    mht.Load
	Samples []mht.Load
}

// HotCPU is thread CPU time for each detection, in microseconds: of the gate
// for every detection, and of the tracker for each that the gate kept. The
// tracker's is lumpy: most detections only wait for the rest of their look,
// and the one that completes a look pays for all of it.
type HotCPU struct {
	Gate, Tracker, Total Spread
	// PerDetection is the mean of gate and tracker together over all
	// detections, the gate's share included.
	PerDetection float64
}

// Queue is what one core serving the detections in order of arrival, each for
// the CPU time that it took, gives.
type Queue struct {
	// Wait is the time from a detection's arrival to the start of its service.
	Wait Spread
	// Latency runs from the measurement to the end of the service of the
	// detection whose call gave the first point that named it, and Arrival from
	// the arrival to that. Both include the seconds that the MHT waits for late
	// files of a look. Unnamed counts the detections that the gate kept and no
	// point named before the end. Update is the latency of those first named by
	// a track that was shown already, and New of those first named when their
	// track was confirmed: the delay of the pipe, and that of confirmation.
	Latency, Arrival Spread
	Update, New      Spread
	Unnamed          int
	// Busy is the longest time that the core was never idle. KeepsUp is whether
	// it stayed under 10 minutes: a core that falls behind is busy to the end.
	Busy    float64
	KeepsUp bool
	// Load is the share of time that the core was busy; Cores the CPU seconds
	// that the busiest minute of arrivals asked for, over 60: as many cores as
	// that minute needs.
	Load, Cores float64
	// Backlog is, every minute, the detections waiting and the seconds of work
	// that they are.
	Backlog []Backlog
}

// Backlog is the state of the queue at one moment.
type Backlog struct {
	T       float64 // seconds since the start
	Waiting int
	Work    float64 // seconds
}

// Serve simulates one core that serves jobs in order of arrival. It gives
// when each starts and ends. arrive must not decrease.
func Serve(arrive, service []float64) (start, end []float64) {
	start, end = make([]float64, len(arrive)), make([]float64, len(arrive))
	free := math.Inf(-1)
	for i, a := range arrive {
		start[i] = max(a, free)
		end[i] = start[i] + service[i]
		free = end[i]
	}
	return
}

// queueOf sums up a simulated queue: arrivals and service in seconds since the
// start, the time each detection was measured, and for each detection the
// index of the one whose service gave the first point that named it (-1 if
// none, -2 if the gate dropped it) and whether that point was of a track shown
// before.
func queueOf(arrive, service, measured []float64, namedBy []int, update []bool) Queue {
	start, end := Serve(arrive, service)
	var q Queue
	wait := make([]float64, len(arrive))
	var lat, arr, upd, fresh []float64
	for i := range arrive {
		wait[i] = start[i] - arrive[i]
		switch j := namedBy[i]; {
		case j >= 0:
			l := end[j] - measured[i]
			lat = append(lat, l)
			arr = append(arr, end[j]-arrive[i])
			if update[i] {
				upd = append(upd, l)
			} else {
				fresh = append(fresh, l)
			}
		case j == -1:
			q.Unnamed++
		}
	}
	q.Wait, q.Latency, q.Arrival = spreadOf(wait), spreadOf(lat), spreadOf(arr)
	q.Update, q.New = spreadOf(upd), spreadOf(fresh)
	if len(arrive) == 0 {
		return q
	}
	// Busy periods: from a start with an idle core to the next idle moment.
	busy := 0.0
	from := start[0]
	work := 0.0
	for i := range arrive {
		work += service[i]
		if i > 0 && start[i] > end[i-1] {
			from = start[i]
		}
		busy = max(busy, end[i]-from)
	}
	q.Busy, q.KeepsUp = busy, busy < 600
	span := max(end[len(end)-1]-arrive[0], 1e-9)
	q.Load = work / span
	perMinute := map[int]float64{}
	for i, a := range arrive {
		perMinute[int(math.Floor(a/60))] += service[i]
	}
	for _, v := range perMinute {
		q.Cores = max(q.Cores, v/60)
	}
	// The backlog at each minute: what arrived and is not done yet.
	i, j := 0, 0 // first not yet arrived, first not yet done
	for t := math.Ceil(arrive[0]/60) * 60; t <= end[len(end)-1]; t += 60 {
		for i < len(arrive) && arrive[i] <= t {
			i++
		}
		for j < i && end[j] <= t {
			j++
		}
		b := Backlog{T: t, Waiting: i - j}
		if i > j {
			b.Work = end[i-1] - t
		}
		q.Backlog = append(q.Backlog, b)
	}
	return q
}

// auc is the chance that a noise detection gets a higher probability than a
// true one, ties counting half.
func auc(noise, truth []float64) float64 {
	if len(noise) == 0 || len(truth) == 0 {
		return 0
	}
	t := slices.Clone(truth)
	slices.Sort(t)
	s := 0.0
	for _, x := range noise {
		lo, _ := slices.BinarySearch(t, x)
		hi := lo
		for hi < len(t) && t[hi] == x {
			hi++
		}
		s += float64(lo) + 0.5*float64(hi-lo)
	}
	return s / float64(len(noise)) / float64(len(t))
}

// HotPath replays the detections of the recording through the gate and the
// MHT, on one thread, and measures it all.
func (r *Recording) HotPath(h HotPath) (*HotPathResult, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	began := time.Now()
	c := h.MHT
	feat := h.Features
	if feat == "" {
		feat = "none"
	}
	mk, ok := HotFeatures[feat]
	if !ok {
		return nil, fmt.Errorf("no features %q; there are %v", feat, slices.Sorted(maps.Keys(HotFeatures)))
	}
	if mk != nil {
		c.Features = mk()
	}
	llr := map[*feed.Detection]float64{}
	if h.Gate != nil {
		if err := h.Gate.Check(); err != nil {
			return nil, err
		}
		if h.Gate.Policy != gate.Drop {
			c.Noise = func(d *feed.Detection) float64 {
				v := llr[d]
				delete(llr, d)
				return v
			}
		}
	}
	tr, err := mht.New(c)
	if err != nil {
		return nil, err
	}
	res := &HotPathResult{Name: h.Name, Gate: h.Gate.Name(), Features: feat, MHT: c.String(), ByKind: map[string]*GateCount{}}
	tr.Sample = func(l mht.Load) {
		l.T -= float64(r.Start.UnixMilli()) / 1000
		res.Load.Samples = append(res.Load.Samples, l)
	}
	t0 := float64(r.Start.UnixMilli()) / 1000
	var items []int // of the detections, in order of arrival
	for i := range r.Items {
		if r.Items[i].Detection != nil {
			items = append(items, i)
		}
	}
	n := len(items)
	arrive, measured := make([]float64, n), make([]float64, n)
	gateCPU, trackCPU := make([]float64, n), make([]float64, n)
	namedBy := make([]int, n)
	update := make([]bool, n)
	shown := map[string]bool{} // tracks with a point
	at := map[string]int{}
	var pNoise, pTrue []float64
	var out []feedtracker.Point
	first := map[string]bool{} // detections named at least once
	keep := func(j int, pts []feedtracker.Point) {
		for _, p := range pts {
			for _, s := range p.Sources {
				if !first[s] {
					first[s] = true
					if k, ok := at[s]; ok && j >= 0 {
						namedBy[k], update[k] = j, shown[p.ID]
					}
				}
			}
			shown[p.ID] = true
		}
		out = append(out, pts...)
	}
	done := n
	for k, i := range items {
		it := &r.Items[i]
		d := it.Detection
		at[d.ID] = k
		namedBy[k] = -1
		arrive[k] = float64(d.Available.UnixMilli())/1000 - t0
		measured[k] = float64(d.Collected.UnixMilli())/1000 - t0
		kind := "true"
		if len(it.Entities) == 0 {
			kind, _, _ = strings.Cut(it.Note, " ") // fixed places add " spot:..."
			kind = "noise: " + kind
			res.Noise++
		} else {
			res.True++
		}
		g := res.ByKind[kind]
		if g == nil {
			g = &GateCount{}
			res.ByKind[kind] = g
		}
		g.Seen++
		a := threadNanos()
		v := gate.Verdict{Keep: true}
		if h.Gate != nil {
			v = h.Gate.Judge(d)
			if v.LLR != 0 {
				llr[d] = v.LLR
			}
		}
		b := threadNanos()
		var pts []feedtracker.Point
		if v.Keep {
			pts = tr.Add(d)
		}
		e := threadNanos()
		gateCPU[k], trackCPU[k] = (b - a).Seconds(), (e - b).Seconds()
		keep(k, pts)
		g.MeanProb += v.Prob
		if len(it.Entities) == 0 {
			pNoise = append(pNoise, v.Prob)
		} else {
			pTrue = append(pTrue, v.Prob)
		}
		if !v.Keep {
			g.Dropped++
			namedBy[k] = -2
			if len(it.Entities) > 0 {
				res.TrueLost++
			}
		} else {
			g.MeanLLR += v.LLR
			if len(it.Entities) == 0 {
				res.NoiseKept++
			}
		}
		if h.Budget > 0 && k%1000 == 999 && time.Since(began) > h.Budget {
			done = k + 1
			break
		}
	}
	res.Finished = done == n
	if res.Finished {
		keep(-1, tr.Finish())
	}
	res.Detections = done
	res.Minutes = arrive[max(0, done-1)] / 60
	for _, g := range res.ByKind {
		g.MeanProb /= float64(max(1, g.Seen))
		g.MeanLLR /= float64(max(1, g.Seen-g.Dropped))
	}
	res.AUC = auc(pNoise, pTrue)
	arrive, measured, namedBy, update = arrive[:done], measured[:done], namedBy[:done], update[:done]
	gateCPU, trackCPU = gateCPU[:done], trackCPU[:done]
	total := make([]float64, done)
	var kept []float64
	for k := range total {
		total[k] = gateCPU[k] + trackCPU[k]
		if namedBy[k] != -2 {
			kept = append(kept, trackCPU[k])
		}
	}
	us := func(v []float64) Spread {
		s := spreadOf(v)
		s.Mean, s.P50, s.P95, s.P99, s.Max = s.Mean*1e6, s.P50*1e6, s.P95*1e6, s.P99*1e6, s.Max*1e6
		return s
	}
	res.CPU = HotCPU{Gate: us(gateCPU), Tracker: us(kept), Total: us(total)}
	res.CPU.PerDetection = res.CPU.Total.Mean
	res.Queue = queueOf(arrive, total, measured, namedBy, update)
	st := &tr.Stats
	res.Load.Scans, res.Load.Trees, res.Load.Problems, res.Load.Assignments = st.Scans, st.Trees, st.Problems, st.Assignments
	res.Load.Decided, res.Load.Points, res.Load.Withdrawn, res.Load.MindDrops = st.Decided, st.Points, st.Withdrawn, st.MindDrops
	res.Load.Largest, res.Load.Most = st.Largest, st.Most
	part := r
	if !res.Finished { // only what was replayed
		p := *r
		p.Items = r.Items[:items[done-1]+1]
		part = &p
	}
	res.Quality = part.hotQuality(out, first, h.Window)
	res.Points = out
	res.Seconds = time.Since(began).Seconds()
	return res, nil
}

// hotQuality holds the points of the tracker against the truth.
func (r *Recording) hotQuality(pts []feedtracker.Point, named map[string]bool, window float64) HotQuality {
	if window <= 0 {
		window = 600
	}
	src := Sources(pts)
	q := HotQuality{Identity: ScoreIdentity(r.Pairs(src)), Changes: r.CountChanges(src)}
	owner := r.Owner()
	kindOf := map[string]string{}
	for i := range r.Items {
		if it := &r.Items[i]; it.Detection != nil && len(it.Entities) == 0 {
			k, _, _ := strings.Cut(it.Note, " ")
			kindOf[it.Detection.ID] = k
		}
	}
	q.NamedByKind, q.TracksByKind = map[string]int{}, map[string]int{}
	// Tracks: what they ever named, and when they were shown.
	type life struct {
		noise, truth int
		from, to     int64
		kinds        map[string]int
	}
	tracks := map[string]*life{}
	for _, p := range pts {
		l := tracks[p.ID]
		if l == nil {
			l = &life{from: p.Issued}
			tracks[p.ID] = l
		}
		l.to = max(l.to, p.Issued)
		for _, s := range p.Sources {
			if owner[s] == "" {
				l.noise++
				if l.kinds == nil {
					l.kinds = map[string]int{}
				}
				l.kinds[kindOf[s]]++
			} else {
				l.truth++
			}
		}
	}
	q.Tracks = len(tracks)
	for _, l := range tracks {
		if l.noise > l.truth {
			q.NoiseTracks++
			q.NoiseTrackSeconds += float64(l.to-l.from) / 1000
			best := ""
			for k, n := range l.kinds {
				if n > l.kinds[best] || n == l.kinds[best] && k < best {
					best = k
				}
			}
			q.TracksByKind[best]++
		}
	}
	for id := range named {
		if owner[id] == "" {
			q.NoiseNamed++
			q.NamedByKind[kindOf[id]]++
		} else {
			q.TrueNamed++
		}
	}
	for id := range src {
		if owner[id] == "" {
			q.NoiseHeld++
		}
	}
	// Entities tracked in each window.
	t0 := r.Start.UnixMilli()
	type cell struct{ seen, tracked map[string]bool }
	var cells []cell
	for i := range r.Items {
		it := &r.Items[i]
		if it.Detection == nil || len(it.Entities) == 0 {
			continue
		}
		w := int(float64(it.Detection.Collected.UnixMilli()-t0) / 1000 / window)
		if w < 0 {
			continue
		}
		for len(cells) <= w {
			cells = append(cells, cell{map[string]bool{}, map[string]bool{}})
		}
		e := it.Entities[0]
		cells[w].seen[e] = true
		if src[it.Detection.ID] != "" {
			cells[w].tracked[e] = true
		}
	}
	sum := 0.0
	for _, c := range cells {
		s := 0.0
		if len(c.seen) > 0 {
			s = float64(len(c.tracked)) / float64(len(c.seen))
		}
		q.TrackedSeries = append(q.TrackedSeries, s)
		sum += s
	}
	q.Tracked = sum / float64(max(1, len(cells)))
	return q
}
