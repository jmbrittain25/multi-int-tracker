package fusion

import (
	"cmp"
	"math"
	"slices"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Record is one version of what the memory holds of an entity, under its
// public ID (see Registry). Every match in it can be taken back: the next
// version then simply lacks it.
type Record = feed.EntityRecord

// Part is one stretch of one of the tracker's tracks.
type Part = feed.EntityPart

// PathItem is one place of the history.
type PathItem = feed.EntityPlace

func clock(t float64) time.Time { return time.UnixMilli(int64(math.Round(t * 1000))).UTC() }

func round(x float64, n int) float64 {
	p := math.Pow10(n)
	return math.Round(x*p) / p
}

// told was what the outside knew of an entity, by pointer. The Registry keeps
// that now, by public ID.
type told struct {
	sum, build uint64
	version    int
	node       *Node
	stream     *Stream
}

// fingerprint changes when an entity does: sum with every hit, build only with
// what belongs to it.
func (e *Entity) fingerprint() (sum, build uint64) {
	const k = 1099511628211
	build = 14695981039346656037
	text := func(s string) {
		for i := range len(s) {
			build = (build ^ uint64(s[i])) * k
		}
		build = (build ^ 255) * k
	}
	n := uint64(0)
	for _, x := range e.Nodes {
		text(x.ID)
		n += uint64(x.Size + 1000*len(x.Loose) + 100000*len(x.Prints))
	}
	if s := e.Stream; s != nil {
		text(s.ID)
		n += uint64(1000*len(s.Reports) + len(s.Loose) + 100000*len(s.Prints))
	}
	return build*k ^ n, build
}

// Record writes down what is known of an entity, as version v of its public
// ID. trail is that of the entity. s are the settings that apply; without
// them, the record says that only the time to forget did.
func (g *Graph) Record(e *Entity, trail *Piece, v *Version, s *Settings) *Record {
	b := g.Beliefs(e)
	from, to := e.Span()
	r := v.record(clock(g.Now))
	if s == nil {
		s = g.Settings
	}
	if s != nil {
		r.Settings = s.For(e.Domain(), b.Class).Entity()
	} else {
		r.Settings = &feed.EntitySettings{Level: "global", Horizon: g.Forget}
	}
	r.Domain, r.Classes, r.Length, r.Sigma = e.Domain().String(), b.Guesses(), round(b.Length, 1), round(b.Sigma, 1)
	r.FirstSeen, r.LastSeen, r.Library = clock(from), clock(to), g.Library
	for i := range r.Classes {
		r.Classes[i].Prob = round(r.Classes[i].Prob, 4)
	}
	sides := map[[2]int]*Side{}
	emit := func(ps []Print) {
		for _, p := range ps {
			r.Emitters = append(r.Emitters, feed.EntityEmitter{Type: p.Type, Freq: p.Freq, SF: p.SF, PRI: p.PRI, SP: p.SP, ID: p.ID, Confidence: p.Confidence})
		}
	}
	for _, n := range e.Nodes {
		if n.Image != nil {
			r.Images = append(r.Images, n.ID)
		}
		if p := n.Piece; p != nil {
			c, known := n.Chance()
			if !known {
				c = 1
			}
			r.Parts = append(r.Parts, Part{Track: p.Track, Part: p.Part, From: clock(n.A.T), To: clock(n.B.T), Hits: len(p.Hits), Prob: round(c, 2)})
			for _, s := range p.Sides {
				k := [2]int{int(s.Az / 15), int(s.El / 15)}
				o := sides[k]
				if o == nil {
					o = &Side{}
					sides[k] = o
				}
				w := float64(s.N) / float64(s.N+o.N)
				o.Az, o.El, o.RCS, o.N = o.Az+w*(s.Az-o.Az), o.El+w*(s.El-o.El), o.RCS+w*(s.RCS-o.RCS), o.N+s.N
			}
		}
		emit(n.Prints)
	}
	for _, s := range sides {
		r.Sides = append(r.Sides, feed.EntitySide{Az: round(s.Az, 1), El: round(s.El, 1), N: s.N, RCS: round(s.RCS, 1)})
	}
	slices.SortFunc(r.Sides, func(a, b feed.EntitySide) int {
		// Sides come from a map: ties must be broken, or two runs differ.
		return cmp.Or(cmp.Compare(a.Az+1000*a.El, b.Az+1000*b.El), cmp.Compare(a.Az, b.Az), cmp.Compare(a.El, b.El),
			cmp.Compare(a.N, b.N), cmp.Compare(a.RCS, b.RCS))
	})
	if s := e.Stream; s != nil {
		r.Address, r.Reports = s.ID, len(s.Reports)
		if s.last != nil {
			r.Name = s.last.Name
		}
		r.AddressP = round(s.chance(), 2)
		emit(s.Prints)
		if g.warn != nil {
			r.Warnings = g.warn(s.ID)
		}
	}
	for _, h := range e.Loose() {
		r.Loose = append(r.Loose, h.ID)
	}
	if trail != nil {
		r.Path = thin(trail.Path)
	}
	return r
}

// thin leaves out what lies between points along a straight way.
func thin(p []Kin) []PathItem {
	o := []PathItem{}
	var last *Kin
	for i := range p {
		k := &p[i]
		if last != nil && i < len(p)-1 {
			dt := k.T - last.T
			turn := math.Abs(math.Remainder(k.Course()-last.Course(), 2*math.Pi))
			if dt < 20 || dt < 600 && turn < 10*geo.Deg && math.Abs(k.Speed()-last.Speed()) < 0.2*last.Speed()+1 {
				continue
			}
		}
		last = k
		o = append(o, PathItem{T: int64(k.T * 1000), Lon: round(k.Lon, 6), Lat: round(k.Lat, 6), Speed: round(k.Speed(), 2), Sigma: round(math.Sqrt((k.P[0][0]+k.P[1][1])/2), 1)})
	}
	return o
}

// chance is how often the last walk found the stream with the entity it has.
func (s *Stream) chance() float64 {
	n := 0
	for _, c := range s.counts {
		n += c
	}
	if n == 0 {
		return 1
	}
	return float64(s.counts[s.ent]) / float64(n)
}

// Point is the newest state of an entity in the format of track files, under
// its public ID.
func (g *Graph) Point(e *Entity, trail *Piece, id, status string) feed.TrackPoint {
	k := *trail.End()
	b := g.Beliefs(e)
	p := feed.TrackPoint{Classes: b.Guesses(), Status: status, Library: g.Library}
	p.ID, p.Issued, p.Kind = id, int64(g.Now*1000), e.Domain()
	if s := e.Stream; s != nil {
		p.Names = []string{s.ID}
		if s.last != nil {
			p.Name = s.last.Name
		}
		if g.warn != nil {
			p.Warnings = g.warn(s.ID)
		}
	}
	alt, sd := 0.0, 10.0
	for i := len(trail.Hits) - 1; i >= 0; i-- {
		if h := trail.Hits[i]; h.AltSD > 0 {
			alt, sd = h.Alt, h.AltSD
			break
		}
	}
	for _, n := range e.Nodes {
		p.Hits += n.Size
	}
	p.State = k.state(alt, sd)
	ahead := []float64{5, 10, 20, 30}
	if p.Kind == wire.Air {
		ahead = []float64{2, 5, 10, 15}
	}
	for _, m := range ahead {
		x := k.Predict(k.T+m*60, between(p.Kind, m*60))
		p.Projected = append(p.Projected, x.state(alt, sd+m*20))
	}
	return p
}

// state writes a Kin as the map wants it.
func (k *Kin) state(alt, sd float64) wire.State {
	r := geo.Transpose(geo.ENU(k.Lon, k.Lat)) // from local axes to Earth-fixed ones
	var c [6][6]float64
	at := [4]int{0, 1, 3, 4} // east, north and their speeds among six
	for i := range 4 {
		for j := range 4 {
			c[at[i]][at[j]] = k.P[i][j]
		}
	}
	c[2][2], c[5][5] = sd*sd, 1
	var o [6][6]float64
	for a := range 2 {
		for b := range 2 {
			for i := range 3 {
				for j := range 3 {
					for x := range 3 {
						for y := range 3 {
							o[3*a+i][3*b+j] += r[i][x] * c[3*a+x][3*b+y] * r[j][y]
						}
					}
				}
			}
		}
	}
	s := wire.State{T: int64(k.T * 1000), Lon: k.Lon, Lat: k.Lat, Alt: float32(alt)}
	v := geo.Vec3{k.VE, k.VN, 0}.Mul(&r)
	s.Vel = [3]float32{float32(v[0]), float32(v[1]), float32(v[2])}
	n := 0
	for i := range 6 {
		for j := i; j < 6; j++ {
			s.Cov[n] = float32(o[i][j])
			n++
		}
	}
	return s
}
