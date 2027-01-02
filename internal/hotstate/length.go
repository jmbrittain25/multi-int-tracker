package hotstate

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Length keeps what a track's looks say of its length as a belief over a grid
// of lengths, from 1.5 to 450 m in steps of 16 %. Each look's extent along the
// line of sight (internal/hrr) is a measurement of the length through the box
// model of hrr.Model: on average Gain·G(a, g)·L, with a spread that grows with
// the length, where a is the aspect and g the grazing angle. The aspect comes
// from the track's course; where the course is unsure, the likelihood is
// averaged over the aspects that it allows, and for a new track with no course
// over all aspects. A look seen end on then says the length; one seen from the
// side says only that the length is at least the width it shows.
//
// A look is compared with the track as the ratio of its likelihood under the
// track's belief to that under the lengths of anything that the search mode
// sees, learned as the tracker runs. Taking a look multiplies the belief by the
// likelihood and mixes back 2 % of the search mode's lengths, so that one bad
// look or a wrong one taken before cannot rule a length out for good.
//
// With Shape, a few numbers of the shape of the profile are compared as well,
// each as a level with a variance in the track (ShapeNumbers); with Gated, RCS
// compared only with looks of a similar geometry.
type Length struct {
	Model  *hrr.Model
	Weight float64
	Least  float64
	Most   float64
	// Mix is the share of the search mode's lengths mixed into a track's belief
	// at each look.
	Mix float64
	// Shape, if true, adds the numbers of ShapeNumbers, each with this weight.
	Shape       bool
	ShapeWeight float64
	Gated       *Gated
	pop         [4][grid]float64 // lengths seen in each search mode, summed beliefs
	popN        [4]float64
	shapes      [4][len(shapeNames)]population

	mu   sync.Mutex
	last *feed.Detection
	look measured
}

// grid is the number of lengths, from exp(lo) to exp(lo+(grid-1)·step) metres.
const (
	grid = 40
	lo   = 0.405 // log 1.5
	step = 0.1463
)

func gridLength(j int) float64 { return math.Exp(lo + float64(j)*step) }

// NewLength has the settings of the study.
func NewLength(shape, gated bool) *Length {
	l := &Length{Model: &hrr.Default, Weight: 1, Least: -12, Most: 6, Mix: 0.02, Shape: shape, ShapeWeight: 0.5}
	if gated {
		l.Gated = NewGated()
	}
	return l
}

// prior is what the lengths of a search mode are taken to be before any is
// seen: a broad log-normal around a typical length.
func prior(k wire.Kind) [grid]float64 {
	m, sd := 3.0, 1.5 // 20 m
	switch k {
	case wire.Ground:
		m, sd = math.Log(7), 0.5
	case wire.Maritime:
		m, sd = math.Log(60), 1.1
	case wire.Air:
		m, sd = math.Log(30), 0.7
	}
	var p [grid]float64
	s := 0.0
	for j := range p {
		z := (lo + float64(j)*step - m) / sd
		p[j] = math.Exp(-0.5 * z * z)
		s += p[j]
	}
	for j := range p {
		p[j] /= s
	}
	return p
}

// population is the belief of anything in a search mode.
func (l *Length) population(k wire.Kind) [grid]float64 {
	p := prior(k)
	const n0 = 20
	n := l.popN[k] + n0
	for j := range p {
		p[j] = (n0*p[j] + l.pop[k][j]) / n
	}
	return p
}

// measured is what one detection's profile says, whatever the course.
type measured struct {
	ok              bool
	kind            wire.Kind
	extent          float64
	seen            float64 // hrr's Seen at the look's SNR
	spread, floor   float64
	width, widthSD  float64
	height, heightS float64
	bearing, el     float64
	hrrLook         hrr.Look
	shape           [len(shapeNames)]float64
}

func table(k, t []float64, x float64) float64 {
	if len(k) == 0 {
		return 1
	}
	if x <= k[0] {
		return t[0]
	}
	for i := 1; i < len(k); i++ {
		if x <= k[i] {
			f := (x - k[i-1]) / (k[i] - k[i-1])
			return t[i-1] + f*(t[i]-t[i-1])
		}
	}
	return t[len(t)-1]
}

// measure reads a detection once for all the tracks that it is compared with.
func (l *Length) measure(d *feed.Detection) measured {
	l.mu.Lock()
	defer l.mu.Unlock()
	if d == l.last {
		return l.look
	}
	m := measured{bearing: d.LookBearing, el: d.Grazing}
	h := hrr.Prepare(d, math.NaN(), d.Grazing)
	m.kind = h.Mode
	if !h.Empty() {
		f := hrr.Extract(&h)
		k := h.Mode
		if k == wire.Unknown {
			k = wire.Ground
		}
		s := &l.Model.Shapes[k]
		m.ok, m.extent, m.hrrLook = true, f.Extent, h
		m.seen = table(s.SNR, s.Seen, h.SNR)
		m.spread, m.floor = table(s.SNR, s.Spread, h.SNR), s.Floor
		m.width, m.widthSD, m.height, m.heightS = s.Width, s.WidthSD, s.Height, s.HeightSD
		m.shape = shapeOf(&f)
		m.hrrLook.Power = nil // not needed again
	}
	l.last, l.look = d, m
	return m
}

// Gauss-Hermite nodes and weights for an average over a normal deviate.
var (
	hermite = [5]float64{-2.8570, -1.3556, 0, 1.3556, 2.8570}
	hweight = [5]float64{0.01126, 0.22208, 0.53333, 0.22208, 0.01126}
)

// likelihood of the look's extent for each length of the grid, averaged over
// the aspects that the course allows.
func (l *Length) likelihood(m *measured, course, sigma float64) (out [grid]float64) {
	var as, ws [10]float64
	n := 0
	doubt := sigma * 180 / math.Pi
	if doubt <= 30 {
		a0 := m.bearing - courseDeg(course)
		for i, z := range hermite {
			as[i], ws[i] = a0+doubt*z, hweight[i]
		}
		n = 5
	} else {
		// Any aspect: the box is the same from a and 180-a, so 0 to 90 will do.
		for i := range 10 {
			as[i], ws[i] = 4.5+9*float64(i), 0.1
		}
		n = 10
	}
	sg, cg := math.Sincos(m.el * math.Pi / 180)
	sg = math.Abs(sg)
	for i := range n {
		a := math.Mod(math.Abs(as[i]), 360)
		if a > 180 {
			a = 360 - a
		}
		look := m.hrrLook
		look.Aspect = a
		gain := l.Model.Gain(&look)
		sa, ca := math.Sincos(a * math.Pi / 180)
		sa, ca = math.Abs(sa), math.Abs(ca)
		g := (ca+m.width*sa)*cg + m.height*sg
		vg := sa*sa*cg*cg*m.widthSD*m.widthSD + sg*sg*m.heightS*m.heightS
		for j := range out {
			p := g * gridLength(j)
			mean := gain * p
			v := m.floor*m.floor + m.spread*m.spread*p*p + gain*gain*gridLength(j)*gridLength(j)*vg
			z := m.extent - mean
			out[j] += ws[i] * math.Exp(-0.5*z*z/v) / math.Sqrt(v)
		}
	}
	return out
}

func (l *Length) New() feedtracker.FeatureState {
	return &lengthState{l: l, g: l.Gated.state()}
}

type lengthState struct {
	l      *Length
	p      [grid]float64 // belief, sums to 1; all 0 before the first look
	n      int
	kind   wire.Kind
	shapes [len(shapeNames)]level
	g      *gatedState
}

func (s *lengthState) Compare(d *feed.Detection, course, sigma float64) float64 {
	v := 0.0
	m := s.l.measure(d)
	if s.n > 0 && m.ok {
		like := s.l.likelihood(&m, course, sigma)
		pop := s.l.population(m.kind)
		var a, b float64
		for j := range like {
			a += s.p[j] * like[j]
			b += pop[j] * like[j]
		}
		if a > 0 && b > 0 {
			v += math.Log(a / b)
		}
		if s.l.Shape {
			v += s.l.ShapeWeight * s.compareShape(&m)
		}
	}
	if s.g != nil {
		v += s.g.compare(d, course, sigma)
	}
	return clamp(s.l.Weight*v, s.l.Least, s.l.Most)
}

func (s *lengthState) Take(d *feed.Detection, course, sigma float64) {
	m := s.l.measure(d)
	s.kind = m.kind
	if s.g != nil {
		s.g.take(d, course, sigma)
	}
	if !m.ok {
		return
	}
	like := s.l.likelihood(&m, course, sigma)
	pop := s.l.population(m.kind)
	if s.n == 0 {
		s.p = pop
	}
	sum := 0.0
	for j := range s.p {
		s.p[j] *= like[j]
		sum += s.p[j]
	}
	if sum <= 0 {
		s.p, sum = pop, 1
	}
	for j := range s.p {
		s.p[j] = (1-s.l.Mix)*s.p[j]/sum + s.l.Mix*pop[j]
		s.l.pop[m.kind][j] += s.p[j]
	}
	s.l.popN[m.kind]++
	s.n++
	if s.l.Shape {
		s.takeShape(&m)
	}
}

func (s *lengthState) Alike(o feedtracker.FeatureState) float64 {
	b, ok := o.(*lengthState)
	if !ok {
		return 0
	}
	v := 0.0
	if s.n > 0 && b.n > 0 {
		pop := s.l.population(s.kind)
		r := 0.0
		for j := range s.p {
			if pop[j] > 0 {
				r += s.p[j] * b.p[j] / pop[j]
			}
		}
		if r > 0 {
			v += math.Log(r)
		}
	}
	if s.g != nil && b.g != nil {
		v += s.g.alike(b.g)
	}
	return clamp(s.l.Weight*v, s.l.Least, s.l.Most)
}

func (s *lengthState) Join(o feedtracker.FeatureState) {
	b, ok := o.(*lengthState)
	if !ok {
		return
	}
	if s.g != nil && b.g != nil {
		s.g.join(b.g)
	}
	if b.n == 0 {
		return
	}
	if s.n == 0 {
		s.p, s.n, s.shapes = b.p, b.n, b.shapes
		return
	}
	pop := s.l.population(s.kind)
	sum := 0.0
	for j := range s.p {
		if pop[j] > 0 {
			s.p[j] *= b.p[j] / pop[j]
		}
		sum += s.p[j]
	}
	for j := range s.p {
		s.p[j] = (1-s.l.Mix)*s.p[j]/max(sum, 1e-300) + s.l.Mix*pop[j]
	}
	s.n += b.n
	for i := range s.shapes {
		s.shapes[i].join(b.shapes[i])
	}
}

// Say gives the median length of the belief and half the spread between its
// 16th and 84th percentiles; no class.
func (s *lengthState) Say() ([]feed.Guess, float64, float64) {
	if s.n == 0 {
		return nil, 0, 0
	}
	q := func(f float64) float64 {
		c := 0.0
		for j, p := range s.p {
			if c+p >= f {
				return lo + (float64(j)+(f-c)/p-0.5)*step
			}
			c += p
		}
		return lo + float64(grid-1)*step
	}
	m := math.Exp(q(0.5))
	sd := (math.Exp(q(0.84)) - math.Exp(q(0.16))) / 2
	return nil, math.Round(m*10) / 10, math.Round(sd*10) / 10
}

func (s *lengthState) Clone() feedtracker.FeatureState {
	o := *s
	if s.g != nil {
		o.g = s.g.clone()
	}
	return &o
}

// MarshalBinary is the state at a handoff: the belief as 40 bytes (each the
// negative log of its share over the largest, in steps of 0.1, up to 25.5),
// the count of looks (uint16), the search mode, then the shape numbers (5
// bytes each, see level.append) if there are
// any, then the gated RCS if there is one.
func (s *lengthState) MarshalBinary() ([]byte, error) {
	top := 0.0
	for _, p := range s.p {
		top = math.Max(top, p)
	}
	b := make([]byte, 0, grid+3)
	for _, p := range s.p {
		x := 25.5
		if p > 0 && top > 0 {
			x = math.Min(-math.Log(p/top), 25.5)
		}
		b = append(b, byte(math.Round(x*10)))
	}
	b = binary.LittleEndian.AppendUint16(b, uint16(min(s.n, math.MaxUint16)))
	b = append(b, byte(s.kind))
	if s.l.Shape {
		for _, x := range s.shapes {
			b = x.append(b)
		}
	}
	if s.g != nil {
		b = s.g.append(b)
	}
	return b, nil
}

func (l *Length) Receive(b []byte) (feedtracker.FeatureState, error) {
	if len(b) < grid+3 {
		return nil, fmt.Errorf("hotstate: a belief of length of %d bytes, not %d", len(b), grid+3)
	}
	s := &lengthState{l: l}
	sum := 0.0
	for j := range s.p {
		s.p[j] = math.Exp(-float64(b[j]) / 10)
		sum += s.p[j]
	}
	for j := range s.p {
		s.p[j] /= sum
	}
	s.n, s.kind = int(binary.LittleEndian.Uint16(b[grid:])), wire.Kind(b[grid+2])
	b = b[grid+3:]
	if l.Shape {
		for i := range s.shapes {
			var err error
			if b, err = s.shapes[i].read(b); err != nil {
				return nil, err
			}
		}
	}
	if l.Gated != nil {
		g, err := l.Gated.read(b)
		if err != nil {
			return nil, err
		}
		s.g = g
	}
	return s, nil
}
