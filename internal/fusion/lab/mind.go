package lab

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// Mind says how often a stand-in for a tracker that keeps several hypotheses
// changes its mind, in events per hour of each track. It works on the output of
// a tracker that never does: the result is what such a tracker could have
// written instead, with the same detections in the end, but for those that it
// lost.
type Mind struct {
	// Swap: a track and one near it swap their tails. The last Back seconds of
	// detections go with them: each track withdraws its own and names the
	// other's.
	Swap float64
	// Doubt: a track takes the detections of one near it for a minute, then
	// withdraws them, and the other names them again.
	Doubt float64
	// Fragment: a track goes on under a new ID, which takes its last Back
	// seconds of detections; the old one is dropped.
	Fragment float64
	// Restart: a track is dropped, and its object is tracked again under a new
	// ID after 5 to 20 minutes. What it was seen by in between belongs to no track.
	Restart float64
	Back    float64 // seconds; 60 if not set
	Near    float64 // metres within which tracks can be confused; 5000 if not set
	Seed    uint64
}

// MindCount says what the stand-in did.
type MindCount struct {
	TrackHours                       float64
	Swaps, Doubts, Fragments, Starts int
	Withdrawn, Taken                 int // detections
}

func (m Mind) any() bool { return m.Swap+m.Doubt+m.Fragment+m.Restart > 0 }

// Parse reads rates such as swap=0.5,doubt=1,fragment=0.5,restart=0.2, and
// back=60 and near=5000 for the seconds and metres. Empty is none.
func (m *Mind) Parse(s string) error {
	for _, kv := range strings.Split(s, ",") {
		if kv == "" {
			continue
		}
		k, v, ok := strings.Cut(kv, "=")
		x, err := strconv.ParseFloat(v, 64)
		if !ok || err != nil || x < 0 {
			return fmt.Errorf("mind: %q is not a name and a number", kv)
		}
		switch k {
		case "swap":
			m.Swap = x
		case "doubt":
			m.Doubt = x
		case "fragment":
			m.Fragment = x
		case "restart":
			m.Restart = x
		case "back":
			m.Back = x
		case "near":
			m.Near = x
		default:
			return fmt.Errorf("mind: no rate %q", k)
		}
	}
	return nil
}

// Unsure makes a tracker change its mind. The points must be in order of issue.
func (m Mind) Unsure(pts []feedtracker.Point) ([]feedtracker.Point, MindCount) {
	var c MindCount
	if !m.any() {
		return pts, c
	}
	back, near := m.Back, m.Near
	if back == 0 {
		back = 60
	}
	if near == 0 {
		near = 5000
	}
	rnd := rand.New(rand.NewPCG(m.Seed, 7))
	type said struct {
		t       int64 // issued, ms
		sources []string
	}
	type track struct {
		vis    string // the ID it is written under now
		n      int    // IDs it had
		last   *feedtracker.Point
		recent []said // under vis
		quiet  int64  // until then nothing is written of it
		seen   int64  // issue of its last point, written or not
		gone   bool
	}
	tracks := map[string]*track{}
	var order []string // of the tracks, for a fixed choice of neighbours
	type fix struct {
		at        int64
		from, to  string // original tracks
		vfrom, vt string // and the IDs they were written under
		dets      []string
	}
	var fixes []*fix
	lend := map[string]*fix{} // by original track: whose detections go to another for now
	var out []feedtracker.Point
	seq := 0
	emit := func(p feedtracker.Point) {
		seq++
		p.File = fmt.Sprintf("%s-m%d", p.ID, seq)
		out = append(out, p)
	}
	recentOf := func(t *track, now int64) []string {
		var o []string
		for _, s := range t.recent {
			if float64(now-s.t)/1000 <= back {
				o = append(o, s.sources...)
			}
		}
		return o
	}
	remember := func(t *track, now int64, sources []string) {
		k := 0
		for k < len(t.recent) && float64(now-t.recent[k].t)/1000 > back {
			k++
		}
		t.recent = append(t.recent[k:], said{now, slices.Clone(sources)})
	}
	newID := func(id string, t *track) string {
		t.n++
		return fmt.Sprintf("%s~%d", id, t.n)
	}
	neighbour := func(id string, p *feedtracker.Point) string {
		best, d := "", near
		for _, o := range order {
			x := tracks[o]
			if o == id || x.gone || x.last == nil || x.last.Status == "dropped" || lend[o] != nil || p.Issued-x.last.Issued > 30000 || x.quiet > p.Issued {
				continue
			}
			if dd := geo.Distance(p.Lon, p.Lat, x.last.Lon, x.last.Lat); dd < d {
				best, d = o, dd
			}
		}
		return best
	}
	flush := func(now int64) {
		sort.SliceStable(fixes, func(i, j int) bool { return fixes[i].at < fixes[j].at })
		for len(fixes) > 0 && fixes[0].at <= now {
			f := fixes[0]
			fixes = fixes[1:]
			delete(lend, f.from)
			if len(f.dets) == 0 {
				continue
			}
			a, b := tracks[f.to], tracks[f.from]
			// The borrower gives them up, and the owner names them again.
			if a.last != nil && a.vis == f.vt && !a.gone {
				p := *a.last
				p.ID, p.Issued, p.Sources, p.Withdrawn, p.Close = f.vt, f.at, nil, f.dets, nil
				emit(p)
				c.Withdrawn += len(f.dets)
			}
			if b.last != nil && !b.gone && b.quiet <= f.at {
				p := *b.last
				p.ID, p.Issued, p.Sources, p.Withdrawn, p.Close = b.vis, f.at, f.dets, nil, nil
				emit(p)
				c.Taken += len(f.dets)
				remember(b, f.at, f.dets)
			}
		}
	}
	for i := range pts {
		p := pts[i]
		flush(p.Issued)
		t := tracks[p.ID]
		if t == nil {
			t = &track{vis: p.ID}
			tracks[p.ID] = t
			order = append(order, p.ID)
		}
		dt := 0.0 // hours since the track's last point
		if t.seen != 0 {
			dt = float64(p.Issued-t.seen) / 3600e3
			c.TrackHours += dt
		}
		t.seen = p.Issued
		if p.Issued < t.quiet {
			if p.Status == "dropped" {
				t.gone = true
			}
			continue // lost for a while: nobody names these
		}
		if f := lend[p.ID]; f != nil {
			// What it sees goes to the other for now.
			f.dets = append(f.dets, p.Sources...)
			if a := tracks[f.to]; a.last != nil && len(p.Sources) > 0 {
				q := *a.last
				q.ID, q.Issued, q.Sources, q.Withdrawn, q.Close = f.vt, p.Issued, p.Sources, nil, nil
				emit(q)
			}
			p.Sources = nil
		}
		event := func(rate float64) bool {
			return rate > 0 && p.Status != "dropped" && t.last != nil && rnd.Float64() < rate*dt
		}
		switch {
		case event(m.Swap):
			o := neighbour(p.ID, &p)
			if o == "" {
				break
			}
			b := tracks[o]
			mine, theirs := recentOf(t, p.Issued), recentOf(b, p.Issued)
			c.Swaps++
			c.Taken += len(mine) + len(theirs)
			// The other's ID follows this object now, with what it saw lately.
			q := p
			q.ID, q.Sources, q.Withdrawn, q.Close = b.vis, slices.Concat(mine, p.Sources), theirs, nil
			emit(q)
			r := *b.last
			r.ID, r.Issued, r.Sources, r.Withdrawn, r.Close = t.vis, p.Issued, theirs, mine, nil
			emit(r)
			t.vis, b.vis = b.vis, t.vis
			t.recent, b.recent = nil, nil
			remember(t, p.Issued, q.Sources)
			remember(b, p.Issued, theirs)
			t.last, b.last = &q, &r
			continue
		case event(m.Doubt):
			o := neighbour(p.ID, &p)
			if o == "" {
				break
			}
			c.Doubts++
			f := &fix{at: p.Issued + 120e3, from: o, to: p.ID, vfrom: tracks[o].vis, vt: t.vis}
			lend[o] = f
			fixes = append(fixes, f)
		case event(m.Fragment):
			c.Fragments++
			mine := recentOf(t, p.Issued)
			d := *t.last
			d.Issued, d.Status, d.Sources, d.Withdrawn, d.Close = p.Issued, "dropped", nil, mine, nil
			emit(d)
			t.vis = newID(p.ID, t)
			p.Sources = slices.Concat(mine, p.Sources)
			c.Withdrawn += len(mine)
			c.Taken += len(mine)
			t.recent = nil
		case event(m.Restart):
			c.Starts++
			d := *t.last
			d.Issued, d.Status, d.Sources, d.Withdrawn, d.Close = p.Issued, "dropped", nil, nil, nil
			emit(d)
			t.vis = newID(p.ID, t)
			t.recent = nil
			t.quiet = p.Issued + int64(300e3+900e3*rnd.Float64())
			continue
		}
		q := p
		q.ID = t.vis
		emit(q)
		remember(t, p.Issued, q.Sources)
		t.last = &q
		if p.Status == "dropped" {
			t.gone = true
		}
	}
	flush(math.MaxInt64)
	slices.SortStableFunc(out, func(a, b feedtracker.Point) int {
		if a.Issued < b.Issued {
			return -1
		} else if a.Issued > b.Issued {
			return 1
		}
		return 0
	})
	return out, c
}
