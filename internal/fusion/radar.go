package fusion

import (
	"math"
	"slices"
	"sort"

	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// radar keeps what radar saw, so that claims can be held against it: the pieces
// by time and place, where it looked at all, and how far its sensors disagree.
type radar struct {
	pieces map[spot][]*Piece
	held   map[spot]map[*Piece]bool
	looked map[spot]int // detections by five minutes and place
	inAir  map[spot]int // of them, by the search for aircraft
	reg    *registration
}

// spot is a square of a quarter of a degree in a stretch of time.
type spot struct{ t, x, y int32 }

const (
	spotDeg  = 0.25
	pieceAge = 600.0 // seconds that one spot of pieces spans
	lookAge  = 300.0 // seconds that one spot of looks spans
)

func spotOf(t, age, lon, lat float64) spot {
	return spot{int32(math.Floor(t / age)), int32(math.Floor(lon / spotDeg)), int32(math.Floor(lat / spotDeg))}
}

func newRadar() *radar {
	return &radar{pieces: map[spot][]*Piece{}, held: map[spot]map[*Piece]bool{}, looked: map[spot]int{}, inAir: map[spot]int{}, reg: newRegistration()}
}

// saw notes that radar looked at a place.
func (r *radar) saw(h *Hit) {
	k := spotOf(h.Obs.T, lookAge, h.Obs.Lon, h.Obs.Lat)
	r.looked[k]++
	if h.Mode == wire.Air {
		r.inAir[k]++
	}
}

// around says whether the search that could see a thing of the domain found
// anything within about 30 km of a place in the five minutes before and after a
// time: that nothing was seen there means nothing otherwise.
func (r *radar) around(t, lon, lat float64, claims wire.Kind) bool {
	k := spotOf(t, lookAge, lon, lat)
	n := 0
	for dt := int32(-1); dt <= 1; dt++ {
		for dx := int32(-1); dx <= 1; dx++ {
			for dy := int32(-1); dy <= 1; dy++ {
				s := spot{k.t + dt, k.x + dx, k.y + dy}
				if claims == wire.Air {
					n += r.inAir[s]
				} else {
					n += r.looked[s] - r.inAir[s]
				}
			}
		}
	}
	return n >= 2
}

// add files a piece under all times and places of its hits.
func (r *radar) add(p *Piece) {
	for _, h := range p.Hits {
		k := spotOf(h.Obs.T, pieceAge, h.Obs.Lon, h.Obs.Lat)
		m := r.held[k]
		if m == nil {
			m = map[*Piece]bool{}
			r.held[k] = m
		}
		if !m[p] {
			m[p] = true
			r.pieces[k] = append(r.pieces[k], p)
		}
	}
}

// near lists pieces that had hits within reach metres of a place, around a time,
// each once and in a fixed order.
func (r *radar) near(t, lon, lat, reach float64) []*Piece {
	k := spotOf(t, pieceAge, lon, lat)
	dy := int32(math.Ceil(reach / (spotDeg * 111e3)))
	dx := int32(math.Ceil(reach / (spotDeg * 111e3 * math.Cos(lat*geo.Deg))))
	var o []*Piece
	seen := map[*Piece]bool{}
	for dt := int32(-1); dt <= 1; dt++ {
		for i := -dx; i <= dx; i++ {
			for j := -dy; j <= dy; j++ {
				for _, p := range r.pieces[spot{k.t + dt, k.x + i, k.y + j}] {
					if !seen[p] {
						seen[p] = true
						o = append(o, p)
					}
				}
			}
		}
	}
	slices.SortFunc(o, func(a, b *Piece) int {
		if a.ID < b.ID {
			return -1
		}
		return 1
	})
	return o
}

// seenAt is where a piece was at a time, if radar saw it within wait seconds.
func seenAt(p *Piece, t, most float64) (Kin, bool) {
	if len(p.Path) == 0 || t < p.Path[0].T-most || t > p.Path[len(p.Path)-1].T+most {
		return Kin{}, false
	}
	// Around gives the state at a time within the piece, and beyond its ends
	// carries the motion on, ever less sure.
	i := sort.Search(len(p.Path), func(i int) bool { return p.Path[i].T >= t })
	if i > 0 && i < len(p.Path) && min(t-p.Path[i-1].T, p.Path[i].T-t) > most {
		return Kin{}, false
	}
	k, _, ok := p.Around(t)
	return k, ok
}

// registration estimates how far the places of each radar sensor are off from
// the others, from the tracker's pieces: when the next hit of a piece comes from
// another sensor, its distance from where the hits before said it would be holds
// the difference of the two sensors' errors. Only differences show, so the
// errors are taken to average to nothing.
type registration struct {
	Sensors []string    `json:"sensors"`
	G       [][]float64 `json:"normal"` // of least squares: G b = g, for east and north alike
	East    []float64   `json:"east"`
	North   []float64   `json:"north"`
	N       []float64   `json:"observations"`

	index map[string]int
}

func newRegistration() *registration { return &registration{index: map[string]int{}} }

func (g *registration) copy() *registration {
	o := newRegistration()
	for _, s := range g.Sensors {
		o.at(s)
	}
	for i := range o.Sensors {
		copy(o.G[i], g.G[i])
		o.East[i], o.North[i], o.N[i] = g.East[i], g.North[i], g.N[i]
	}
	return o
}

func (g *registration) at(sensor string) int {
	if g.index == nil {
		g.index = map[string]int{}
		for i, s := range g.Sensors {
			g.index[s] = i
		}
	}
	if i, ok := g.index[sensor]; ok {
		return i
	}
	i := len(g.Sensors)
	g.index[sensor] = i
	g.Sensors = append(g.Sensors, sensor)
	for j := range g.G {
		g.G[j] = append(g.G[j], 0)
	}
	g.G = append(g.G, make([]float64, i+1))
	g.East, g.North, g.N = append(g.East, 0), append(g.North, 0), append(g.N, 0)
	return i
}

// add takes the pairs of one piece that will get no more hits.
func (g *registration) add(p *Piece) {
	if len(p.steps) != len(p.Hits) {
		return
	}
	for i := 1; i < len(p.Hits); i++ {
		a, b := p.Hits[i-1], p.Hits[i]
		if a.Sensor == b.Sensor || a.Sensor == "" || b.Sensor == "" {
			continue
		}
		pred := &p.steps[i].Pred
		if b.Obs.T-a.Obs.T > 900 {
			continue
		}
		e, n := geo.Offset(pred.Lon, pred.Lat, b.Obs.Lon, b.Obs.Lat)
		var s mat4
		s[0][0], s[0][1], s[1][0], s[1][1] = pred.P[0][0]+b.Obs.R[0], pred.P[0][1]+b.Obs.R[1], pred.P[1][0]+b.Obs.R[1], pred.P[1][1]+b.Obs.R[2]
		v := (s[0][0] + s[1][1]) / 2
		if v <= 0 || (e*e+n*n)/v > 16 { // a turn or a swap, not a bias
			continue
		}
		w := 1 / (v + 100*100) // errors of one place are not all of the noise
		x, y := g.at(a.Sensor), g.at(b.Sensor)
		g.G[x][x] += w
		g.G[y][y] += w
		g.G[x][y] -= w
		g.G[y][x] -= w
		// The difference b - a, seen as (e, n).
		g.East[y] += w * e
		g.East[x] -= w * e
		g.North[y] += w * n
		g.North[x] -= w * n
		g.N[x]++
		g.N[y]++
	}
}

// solve gives each sensor's error, east and north, and how well it is known.
func (g *registration) solve() (east, north, sigma []float64) {
	n := len(g.Sensors)
	if n < 2 {
		return nil, nil, nil
	}
	// The gauge: errors weighted by their observations add to nothing. A weak
	// pull towards nothing keeps the sensors with little data small.
	total, mean := 0.0, 0.0
	for i := range n {
		total += g.N[i]
		mean += g.G[i][i]
	}
	mean /= float64(n)
	if total == 0 || mean == 0 {
		return nil, nil, nil
	}
	const prior = 60.0 // metres that a sensor's error is taken to be, one sigma
	m, inv := make([][]float64, n), make([][]float64, n)
	for i := range n {
		m[i] = slices.Clone(g.G[i])
		for j := range n {
			m[i][j] += mean * float64(n) * g.N[i] * g.N[j] / (total * total)
		}
		m[i][i] += 1 / (prior * prior)
		inv[i] = make([]float64, n)
		inv[i][i] = 1
	}
	// Invert by Gauss-Jordan; the matrix is positive definite.
	for c := range n {
		p := m[c][c]
		if p <= 0 {
			return nil, nil, nil
		}
		for j := range n {
			m[c][j] /= p
			inv[c][j] /= p
		}
		for r := range n {
			if r == c || m[r][c] == 0 {
				continue
			}
			f := m[r][c]
			for j := range n {
				m[r][j] -= f * m[c][j]
				inv[r][j] -= f * inv[c][j]
			}
		}
	}
	east, north, sigma = make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range n {
		for j := range n {
			east[i] += inv[i][j] * g.East[j]
			north[i] += inv[i][j] * g.North[j]
		}
		sigma[i] = math.Sqrt(max(inv[i][i], 0))
	}
	return east, north, sigma
}
