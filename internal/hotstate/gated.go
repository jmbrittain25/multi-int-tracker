package hotstate

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Gated compares the RCS of a look only with what the track has seen from a
// similar side and at a similar grazing angle. RCS depends on the side that a
// radar sees: a few degrees of aspect, or another satellite at another grazing
// angle, can change it by several dB. A level of RCS for the whole track (as
// fusion.Attributes keeps) then calls the same ship another one; here, a look
// from a side that the track has not been seen from says nothing at all.
//
// Each track keeps a small table: a cell for each sector of 15 degrees of the
// side it is seen from (0 to 360, from the bow to the right, as port and
// starboard differ) and each of three bands of grazing angle (below 15, 15 to
// 35, above 35 degrees). A cell holds the level of RCS of its looks in dB with
// its variance, the mean side and grazing angle of those looks, the time of the
// last one and its satellite. At most MaxCells cells are kept; the one seen
// longest ago goes first.
//
// A new look is compared with the cell that predicts it best among those within
// MaxAspect degrees of side and MaxGrazing degrees of grazing. The variance of
// that prediction grows with the distance in side and in grazing from where the
// cell's looks were taken, with the time since, and when the satellite is
// another one: V = P + R + A·|Δside| + G·|Δgrazing| + Q·Δt + S·[other
// satellite], with the numbers of the search mode (Params). Without such a
// cell, RCS says nothing.
//
// The side needs the course of the track. Before the track has a course good
// to Doubt degrees, its looks wait (at most two, with the bearing that they
// were seen from) until it has one, and are then put where that course says.
type Gated struct {
	MaxCells   int
	MaxAspect  float64 // degrees
	MaxGrazing float64 // degrees
	Doubt      float64 // degrees of course sigma beyond which the side is unknown
	Params     [4]GateParams
	pop        [4]population // of RCS, by search mode
}

// GateParams say how RCS varies from look to look for one search mode, in dB²:
// R for a look, A for each degree of side, G for each degree of grazing, Q for
// each second, S for another satellite. Fitted on the base run (see RCS.md).
type GateParams struct{ R, A, G, Q, S float64 }

// GateTuned are the parameters fitted on the base run, for the simulator's RCS
// as it is ("normal") and for the harsh RCS of Harshness("harsh"), by search
// mode (wire.Kind: unknown, ground, maritime, air).
var GateTuned = map[string][4]GateParams{
	"normal": {
		{R: 9, A: 0.37, G: 0.35, Q: 0.16 / 3600, S: 0.9},
		{R: 9, A: 0.37, G: 0.35, Q: 0.16 / 3600, S: 0.9},
		{R: 2.3, A: 0.15, G: 0.61, Q: 0, S: 0.6},
		{R: 7.6, A: 0.19, G: 0.37, Q: 0.85 / 3600, S: 0.9},
	},
	"harsh": {
		{R: 29, A: 0.93, G: 0.89, Q: 0, S: 15.6},
		{R: 29, A: 0.93, G: 0.89, Q: 0, S: 15.6},
		{R: 19.3, A: 0.85, G: 0.96, Q: 0, S: 21.7},
		{R: 27, A: 0.76, G: 1.04, Q: 0.27 / 3600, S: 15.8},
	},
}

// GateSetting names the entry of GateTuned that NewGated uses.
var GateSetting = "normal"

// NewGated has the settings of the study.
func NewGated() *Gated {
	p, ok := GateTuned[GateSetting]
	if !ok {
		p = GateTuned["normal"]
	}
	return &Gated{MaxCells: 8, MaxAspect: 20, MaxGrazing: 8, Doubt: 25, Params: p}
}

// cell is one sector of side and band of grazing.
type cell struct {
	key       uint8   // sector*3 + band
	side, el  float64 // mean of its looks, degrees
	level, p  float64 // dB, dB²
	t         float64 // seconds, of its last look
	n         int
	satellite uint16
}

type waiting struct {
	bearing, el, rcs, t float64
	satellite           uint16
}

type gatedState struct {
	g     *Gated
	cells []cell
	wait  []waiting
	kind  wire.Kind
}

func (g *Gated) state() *gatedState {
	if g == nil {
		return nil
	}
	return &gatedState{g: g}
}

func band(el float64) int {
	switch {
	case el < 15:
		return 0
	case el < 35:
		return 1
	}
	return 2
}

func seconds(d *feed.Detection) float64 { return float64(d.Collected.UnixMilli()) / 1000 }

func satellite(name string) uint16 { return uint16(hash(name)) }

// angle is the difference of two sides, 0 to 180 degrees.
func angle(a, b float64) float64 {
	x := math.Mod(math.Abs(a-b), 360)
	return math.Min(x, 360-x)
}

func (s *gatedState) popRCS(k wire.Kind) (mean, sd float64) { return s.g.pop[k].stats(20, 20, 12, 2) }

// compare is the log likelihood ratio of the RCS of a look against the cell
// that predicts it best, or 0.
func (s *gatedState) compare(d *feed.Detection, course, sigma float64) float64 {
	doubt := sigma * 180 / math.Pi
	if len(s.cells) == 0 || doubt > s.g.Doubt {
		return 0
	}
	k := wire.ParseKind(d.Mode)
	pr := &s.g.Params[k]
	side := math.Mod(d.LookBearing-courseDeg(course)+720, 360)
	t, sat := seconds(d), satellite(d.Sensor)
	best := math.Inf(1)
	var level float64
	for i := range s.cells {
		c := &s.cells[i]
		da, de := angle(side, c.side), math.Abs(d.Grazing-c.el)
		if da > s.g.MaxAspect || de > s.g.MaxGrazing {
			continue
		}
		v := c.p + pr.R + pr.A*(da+doubt) + pr.G*de + pr.Q*math.Abs(t-c.t)
		if sat != c.satellite {
			v += pr.S
		}
		if v < best {
			best, level = v, c.level
		}
	}
	if math.IsInf(best, 1) {
		return 0
	}
	rm, rsd := s.popRCS(k)
	return gauss(d.RCS-level, math.Sqrt(best+d.RCSSigma*d.RCSSigma)) - gauss(d.RCS-rm, rsd)
}

func (s *gatedState) take(d *feed.Detection, course, sigma float64) {
	s.kind = wire.ParseKind(d.Mode)
	s.g.pop[s.kind].add(d.RCS)
	w := waiting{d.LookBearing, d.Grazing, d.RCS, seconds(d), satellite(d.Sensor)}
	if sigma*180/math.Pi > s.g.Doubt {
		if len(s.wait) == 2 {
			s.wait = s.wait[1:]
		}
		s.wait = append(s.wait, w)
		return
	}
	c := courseDeg(course)
	for _, x := range s.wait {
		s.put(x, c)
	}
	s.wait = s.wait[:0]
	s.put(w, c)
}

// put puts a look into its cell, with the course c in degrees.
func (s *gatedState) put(w waiting, c float64) {
	pr := &s.g.Params[s.kind]
	side := math.Mod(w.bearing-c+720, 360)
	key := uint8(int(side/15)%24*3 + band(w.el))
	r := pr.R
	for i := range s.cells {
		x := &s.cells[i]
		if x.key != key {
			continue
		}
		// Within a cell, looks from a little apart agree less.
		p := x.p + pr.A*angle(side, x.side) + pr.G*math.Abs(w.el-x.el) + pr.Q*math.Abs(w.t-x.t)
		k := p / (p + r)
		x.level, x.p = x.level+k*(w.rcs-x.level), (1-k)*p
		n := float64(x.n + 1)
		x.side = math.Mod(x.side+angleStep(x.side, side)/n+360, 360)
		x.el += (w.el - x.el) / n
		x.t, x.n, x.satellite = math.Max(x.t, w.t), x.n+1, w.satellite
		return
	}
	if len(s.cells) >= s.g.MaxCells {
		old := 0
		for i := range s.cells {
			if s.cells[i].t < s.cells[old].t {
				old = i
			}
		}
		s.cells = append(s.cells[:old], s.cells[old+1:]...)
	}
	s.cells = append(s.cells, cell{key: key, side: side, el: w.el, level: w.rcs, p: r, t: w.t, n: 1, satellite: w.satellite})
}

// angleStep is b - a, the short way round, in degrees.
func angleStep(a, b float64) float64 {
	x := math.Mod(b-a+540, 360) - 180
	return x
}

// alike compares two tracks' cells that lie close, as a track does with a look.
func (s *gatedState) alike(o *gatedState) float64 {
	pr := &s.g.Params[s.kind]
	best := math.Inf(1)
	var dl float64
	for i := range s.cells {
		a := &s.cells[i]
		for j := range o.cells {
			b := &o.cells[j]
			da, de := angle(a.side, b.side), math.Abs(a.el-b.el)
			if da > s.g.MaxAspect || de > s.g.MaxGrazing {
				continue
			}
			if v := a.p + b.p + pr.A*da + pr.G*de + pr.Q*math.Abs(a.t-b.t); v < best {
				best, dl = v, a.level-b.level
			}
		}
	}
	if math.IsInf(best, 1) {
		return 0
	}
	_, rsd := s.popRCS(s.kind)
	return gauss(dl, math.Sqrt(best)) - gauss(dl, math.Sqrt2*rsd)
}

// join takes in the cells of another track, those of the same key fused.
func (s *gatedState) join(o *gatedState) {
	for _, b := range o.cells {
		found := false
		for i := range s.cells {
			if a := &s.cells[i]; a.key == b.key {
				w := b.p / (a.p + b.p)
				a.level, a.p = w*a.level+(1-w)*b.level, a.p*b.p/(a.p+b.p)
				a.n += b.n
				a.t = math.Max(a.t, b.t)
				found = true
				break
			}
		}
		if !found && len(s.cells) < s.g.MaxCells {
			s.cells = append(s.cells, b)
		}
	}
}

func (s *gatedState) clone() *gatedState {
	o := *s
	o.cells = append([]cell(nil), s.cells...)
	o.wait = append([]waiting(nil), s.wait...)
	return &o
}

// append writes the table at a handoff: the time of the newest look as
// seconds (uint32), the search mode, the counts of cells and waiting looks
// (bytes), then 11 bytes for each cell: key, side within its sector (1/17
// degree), grazing (1/4 degree), level (1/100 dB, int16), variance (1/4 dB²),
// looks (up to 255), seconds before the newest (uint16, up to 18 hours) and
// the satellite (uint16 hash); and 10 bytes for each waiting look.
func (s *gatedState) append(b []byte) []byte {
	newest := 0.0
	for _, c := range s.cells {
		newest = math.Max(newest, c.t)
	}
	for _, w := range s.wait {
		newest = math.Max(newest, w.t)
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(newest))
	b = append(b, byte(s.kind), byte(len(s.cells)), byte(len(s.wait)))
	age := func(t float64) uint16 { return uint16(clamp(newest-t, 0, math.MaxUint16)) }
	for _, c := range s.cells {
		in := c.side - 15*float64(int(c.side/15))
		b = append(b, c.key, byte(clamp(in*17, 0, 255)), byte(clamp(c.el*4, 0, 255)))
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(clamp(c.level*100, -32768, 32767))))
		b = append(b, byte(clamp(c.p*4, 0, 255)), byte(min(c.n, 255)))
		b = binary.LittleEndian.AppendUint16(b, age(c.t))
		b = binary.LittleEndian.AppendUint16(b, c.satellite)
	}
	for _, w := range s.wait {
		b = binary.LittleEndian.AppendUint16(b, uint16(clamp(w.bearing*100, 0, 36000)))
		b = append(b, byte(clamp(w.el*4, 0, 255)))
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(clamp(w.rcs*100, -32768, 32767))))
		b = append(b, 0)
		b = binary.LittleEndian.AppendUint16(b, age(w.t))
		b = binary.LittleEndian.AppendUint16(b, w.satellite)
	}
	return b
}

func (g *Gated) read(b []byte) (*gatedState, error) {
	if len(b) < 7 {
		return nil, fmt.Errorf("hotstate: a table of RCS of %d bytes", len(b))
	}
	newest := float64(binary.LittleEndian.Uint32(b))
	s := &gatedState{g: g, kind: wire.Kind(b[4])}
	nc, nw := int(b[5]), int(b[6])
	b = b[7:]
	if len(b) != 11*nc+10*nw {
		return nil, fmt.Errorf("hotstate: a table of RCS of %d cells and %d waiting looks in %d bytes", nc, nw, len(b))
	}
	for range nc {
		c := cell{key: b[0], el: float64(b[2]) / 4, level: float64(int16(binary.LittleEndian.Uint16(b[3:]))) / 100,
			p: float64(b[5]) / 4, n: int(b[6]), t: newest - float64(binary.LittleEndian.Uint16(b[7:])), satellite: binary.LittleEndian.Uint16(b[9:])}
		c.side = 15*float64(c.key/3) + float64(b[1])/17
		s.cells = append(s.cells, c)
		b = b[11:]
	}
	for range nw {
		s.wait = append(s.wait, waiting{bearing: float64(binary.LittleEndian.Uint16(b)) / 100, el: float64(b[2]) / 4,
			rcs: float64(int16(binary.LittleEndian.Uint16(b[3:]))) / 100, t: newest - float64(binary.LittleEndian.Uint16(b[6:])), satellite: binary.LittleEndian.Uint16(b[8:])})
		b = b[10:]
	}
	return s, nil
}
