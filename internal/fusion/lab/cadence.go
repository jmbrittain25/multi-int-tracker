package lab

import (
	"cmp"
	"context"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// This measures how well the tracker alone holds on to things, to learn how
// often a radar has to look: the truth at every state written, not only at
// whole minutes.

// Sample is where an entity truly was at one moment.
type Sample struct {
	T, Lon, Lat, VE, VN float64
	Domain              wire.Kind
}

// FineTruth reads the true states of a run as often as they were written, of
// the entities named.
func FineTruth(ctx context.Context, s *objstore.Store, run string, keep map[string]bool) (map[string][]Sample, error) {
	out := map[string][]Sample{}
	err := each(ctx, s, strings.Trim(run, "/")+"/"+feed.Truth+"/states/", func(t *feed.StateRow) {
		if keep[t.Object] {
			out[t.Object] = append(out[t.Object], Sample{float64(t.T) / 1000, t.Lon, t.Lat, float64(t.VE), float64(t.VN), wire.ParseKind(t.Kind)})
		}
	})
	for _, l := range out {
		slices.SortFunc(l, func(a, b Sample) int { return cmp.Compare(a.T, b.T) })
	}
	return out, err
}

// Area is a box in degrees: west, south, east, north.
type Area [4]float64

func (a Area) has(lon, lat float64) bool {
	return lon >= a[0] && lat >= a[1] && lon <= a[2] && lat <= a[3]
}

// Hold says how well tracks held on to the things of one domain that moved in
// the area.
type Hold struct {
	Domain   string
	Entities int     // that moved in the area for a minute or more
	Minutes  float64 // of moving there, summed over them
	Covered  float64 // share of that time with a track that holds the entity
	Near     float64 // share with such a track within NearM of the truth
	NearM    float64
	Median   float64 // metres of position error, where held
	P90      float64
	Velocity float64 // median error of the velocity, m/s
	Tracks   float64 // track IDs that held each entity, on average
	Breaks   float64 // changes of the track that holds an entity, per hour held
	// Flips are those changes back to a track that held the entity before: two
	// tracks of one thing taking turns, not a track lost.
	Flips float64
	// Swaps are times per hour held that a track of an entity of the domain went
	// on to another entity: the error that sends a track's history astray.
	Swaps float64
	First float64 // median seconds from the first detection to a track
	Never int     // entities that no track ever held
}

// Cadence is what one rate of looking gave.
type Cadence struct {
	Every      float64 // seconds between looks at a place
	Detections int
	Points     int
	Tracks     int
	False      float64 // tracks of nothing real, per hour
	Mixed      float64 // share of the tracks' detections that are of another than the track's main entity
	Domains    []Hold
}

// Held measures the tracks against the fine truth, from after a warm-up to the
// end. A track holds an entity while its latest point is no older than hold
// seconds and its latest detections are mostly of that entity.
func (r *Recording) Held(pts []feedtracker.Point, truth map[string][]Sample, area Area, every, hold float64) Cadence {
	owner := r.Owner()
	out := Cadence{Every: every, Points: len(pts)}
	first := map[string]float64{} // first detection of each entity
	for i := range r.Items {
		d := r.Items[i].Detection
		if d == nil {
			continue
		}
		out.Detections++
		if e := owner[d.ID]; e != "" {
			t := float64(d.Collected.UnixMilli()) / 1000
			if f, ok := first[e]; !ok || t < f {
				first[e] = t
			}
		}
	}
	// Whom each point is of: most of its own detections, and of a point without
	// any, the one before.
	slices.SortStableFunc(pts, func(a, b feedtracker.Point) int { return cmp.Compare(a.T, b.T) })
	now := map[string]string{} // entity, by track
	swaps := map[string]int{}  // by the entity that a track left for another
	type holding struct {
		entity, next string // that the track holds, and that it may be going on with
		n            int    // looks in a row of next
	}
	held := map[string]holding{}            // by track
	all := map[string]map[string]int{}      // detections of each entity, by track
	of := map[string][]*feedtracker.Point{} // points, by entity, in order of their time
	born := map[string]float64{}            // first point of an entity, by issue
	for i := range pts {
		p := &pts[i]
		if len(p.Sources) > 0 {
			c := map[string]int{}
			for _, s := range p.Sources {
				c[owner[s]]++
			}
			// A tie goes to an entity rather than to false alarms ("").
			best := ""
			for k, v := range c {
				if v > c[best] || v == c[best] && k > best {
					best = k
				}
			}
			// A swap is counted once the track has gone on with another entity
			// for three looks in a row: one stray detection is no swap.
			switch h := held[p.ID]; {
			case best == "" || best == h.entity:
				held[p.ID] = holding{entity: h.entity}
			case h.entity == "":
				held[p.ID] = holding{entity: best}
			case best == h.next && h.n >= 2:
				swaps[h.entity]++
				held[p.ID] = holding{entity: best}
			case best == h.next:
				held[p.ID] = holding{h.entity, best, h.n + 1}
			default:
				held[p.ID] = holding{h.entity, best, 1}
			}
			now[p.ID] = best
			if all[p.ID] == nil {
				all[p.ID] = map[string]int{}
			}
			for k, v := range c {
				all[p.ID][k] += v
			}
		}
		if p.Status == "dropped" {
			continue
		}
		if e := now[p.ID]; e != "" {
			of[e] = append(of[e], p)
			at := float64(p.Issued) / 1000
			if b, ok := born[e]; !ok || at < b {
				born[e] = at
			}
		}
	}
	out.Tracks = len(all)
	junk, mixed, total := 0, 0, 0
	for _, c := range all {
		best, n, sum := "", 0, 0
		for k, v := range c {
			sum += v
			if v > n || v == n && k > best {
				best, n = k, v
			}
		}
		if best == "" {
			junk++
			continue
		}
		mixed += sum - n - c[""]
		total += sum - c[""]
	}
	if total > 0 {
		out.Mixed = float64(mixed) / float64(total)
	}
	start := float64(r.Start.Unix()) + 300
	end := float64(r.End.Unix())
	if hours := (end - float64(r.Start.Unix())) / 3600; hours > 0 {
		out.False = float64(junk) / hours
	}

	type acc struct {
		n, covered, near int
		err, vel, first  []float64
		tracks, breaks   int
		flips, swaps     int
		entities, never  int
	}
	near := [4]float64{wire.Ground: 100, wire.Maritime: 200, wire.Air: 500}
	sum := [4]acc{}
	const step = 5.0
	for _, e := range sortedNames(truth) {
		l := truth[e]
		points := of[e]
		var dom wire.Kind
		moving, covered, nearN, breaks, flips := 0, 0, 0, 0, 0
		var errs, vels []float64
		ids := map[string]bool{}
		was := ""
		for t := math.Ceil(start/step) * step; t <= end; t += step {
			i := sort.Search(len(l), func(i int) bool { return l[i].T >= t })
			if i == 0 || i >= len(l) || l[i].T-l[i-1].T > 10 {
				continue
			}
			a, b := l[i-1], l[i]
			f := (t - a.T) / (b.T - a.T)
			lon, lat := a.Lon+f*(b.Lon-a.Lon), a.Lat+f*(b.Lat-a.Lat)
			ve, vn := a.VE+f*(b.VE-a.VE), a.VN+f*(b.VN-a.VN)
			speed := math.Hypot(ve, vn)
			if !area.has(lon, lat) || speed < 1 || a.Domain == wire.Air && speed < 15 {
				continue
			}
			dom = a.Domain
			moving++
			j := sort.Search(len(points), func(j int) bool { return float64(points[j].T)/1000 > t })
			if j == 0 || t-float64(points[j-1].T)/1000 > hold {
				continue
			}
			p := points[j-1]
			rot := geo.ENU(p.Lon, p.Lat)
			v := geo.Vec3{float64(p.Vel[0]), float64(p.Vel[1]), float64(p.Vel[2])}.Mul(&rot)
			dt := t - float64(p.T)/1000
			x, y := geo.Step(p.Lon, p.Lat, v[0]*dt, v[1]*dt)
			d := geo.Distance(x, y, lon, lat)
			covered++
			if d < near[dom] {
				nearN++
			}
			errs = append(errs, d)
			vels = append(vels, math.Hypot(v[0]-ve, v[1]-vn))
			if was != "" && p.ID != was {
				breaks++
				if ids[p.ID] {
					flips++
				}
			}
			was = p.ID
			ids[p.ID] = true
		}
		if float64(moving)*step < 60 {
			continue
		}
		s := &sum[dom]
		s.entities++
		s.n += moving
		s.covered += covered
		s.near += nearN
		s.err = append(s.err, errs...)
		s.vel = append(s.vel, vels...)
		s.breaks += breaks
		s.flips += flips
		s.swaps += swaps[e]
		if covered == 0 {
			s.never++
		} else {
			s.tracks += len(ids)
		}
		if at, ok := born[e]; ok {
			s.first = append(s.first, at-first[e])
		}
	}
	for _, k := range []wire.Kind{wire.Ground, wire.Maritime, wire.Air} {
		s := &sum[k]
		h := Hold{Domain: []string{"", "ground", "maritime", "air"}[k], Entities: s.entities, Minutes: float64(s.n) * step / 60, NearM: near[k], Never: s.never}
		if s.n > 0 {
			h.Covered, h.Near = float64(s.covered)/float64(s.n), float64(s.near)/float64(s.n)
		}
		if n := len(s.err); n > 0 {
			slices.Sort(s.err)
			slices.Sort(s.vel)
			h.Median, h.P90, h.Velocity = s.err[n/2], s.err[n*9/10], s.vel[n/2]
		}
		if held := s.entities - s.never; held > 0 {
			h.Tracks = float64(s.tracks) / float64(held)
		}
		if s.covered > 0 {
			hours := float64(s.covered) * step / 3600
			h.Breaks, h.Flips, h.Swaps = float64(s.breaks)/hours, float64(s.flips)/hours, float64(s.swaps)/hours
		}
		if n := len(s.first); n > 0 {
			slices.Sort(s.first)
			h.First = s.first[n/2]
		}
		out.Domains = append(out.Domains, h)
	}
	return out
}

func sortedNames(m map[string][]Sample) []string {
	o := make([]string, 0, len(m))
	for k := range m {
		o = append(o, k)
	}
	slices.Sort(o)
	return o
}
