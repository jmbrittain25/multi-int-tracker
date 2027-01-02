package hotstate

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Attr is the length of fusion.Attributes without its RCS (rcs-off), or with RCS
// gated by geometry (rcs-gated). The length is read as Attributes reads it: the
// spread of the profile above four times noise, less the resolution, over the
// share of the length that the line of sight sees at the track's course, as the
// log of metres with a variance, filtered in the track as one more dimension of
// its state. It is compared with the track's own, less with anything of the
// search mode.
type Attr struct {
	// Weight of a comparison, and its limits.
	Weight, Least, Most float64
	// Gated, if not nil, adds RCS compared with looks of a similar geometry.
	Gated *Gated
	pop   [4]population // of the log length, by search mode
}

// NewAttr has the weights and limits of fusion.Attributes.
func NewAttr(gated bool) *Attr {
	a := &Attr{Weight: 1, Least: -12, Most: 6}
	if gated {
		a.Gated = NewGated()
	}
	return a
}

func (a *Attr) New() feedtracker.FeatureState { return &attrState{a: a, g: a.Gated.state()} }

type attrState struct {
	a     *Attr
	l, pl float64 // log metres and its variance
	n     int     // looks with a length
	kind  wire.Kind
	g     *gatedState // nil without RCS
}

// lengthLook is what a detection says of the log of the length.
func lengthLook(d *feed.Detection, course, sigma float64) (x, sd float64, ok bool) {
	ext, sd, seen, ok := fusion.Extent(d, course, sigma)
	if !ok {
		return 0, 0, false
	}
	return math.Log(ext / seen), sd, true
}

func (a *Attr) popLength(k wire.Kind) (mean, sd float64) { return a.pop[k].stats(20, 2.5, 1.5, 0.2) }

func (s *attrState) Compare(d *feed.Detection, course, sigma float64) float64 {
	v := 0.0
	if s.n > 0 {
		if x, sd, ok := lengthLook(d, course, sigma); ok {
			em, esd := s.a.popLength(wire.ParseKind(d.Mode))
			v += gauss(x-s.l, math.Sqrt(s.pl+sd*sd)) - gauss(x-em, esd)
		}
	}
	if s.g != nil {
		v += s.g.compare(d, course, sigma)
	}
	return clamp(s.a.Weight*v, s.a.Least, s.a.Most)
}

func (s *attrState) Take(d *feed.Detection, course, sigma float64) {
	s.kind = wire.ParseKind(d.Mode)
	if s.g != nil {
		s.g.take(d, course, sigma)
	}
	x, sd, ok := lengthLook(d, course, sigma)
	if !ok {
		return
	}
	s.a.pop[s.kind].add(x)
	if s.n == 0 {
		s.l, s.pl = x, sd*sd+0.25
	} else {
		k := s.pl / (s.pl + sd*sd)
		s.l, s.pl = s.l+k*(x-s.l), (1-k)*s.pl
	}
	s.n++
}

func (s *attrState) Alike(o feedtracker.FeatureState) float64 {
	b, ok := o.(*attrState)
	if !ok {
		return 0
	}
	v := 0.0
	if s.n > 0 && b.n > 0 {
		_, esd := s.a.popLength(s.kind)
		v += gauss(s.l-b.l, math.Sqrt(s.pl+b.pl)) - gauss(s.l-b.l, math.Sqrt2*esd)
	}
	if s.g != nil && b.g != nil {
		v += s.g.alike(b.g)
	}
	return clamp(s.a.Weight*v, s.a.Least, s.a.Most)
}

func (s *attrState) Join(o feedtracker.FeatureState) {
	b, ok := o.(*attrState)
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
		s.l, s.pl, s.n = b.l, b.pl, b.n
		return
	}
	w := b.pl / (s.pl + b.pl)
	s.l, s.pl = w*s.l+(1-w)*b.l, s.pl*b.pl/(s.pl+b.pl)
	s.n += b.n
}

// Say gives no class: a length alone names classes badly (docs/fusion/TRADE.md).
func (s *attrState) Say() ([]feed.Guess, float64, float64) {
	if s.n == 0 {
		return nil, 0, 0
	}
	l := math.Exp(s.l)
	return nil, math.Round(l*10) / 10, math.Round(l*math.Sqrt(s.pl)*10) / 10
}

// Clone copies the state, for the branches of the MHT.
func (s *attrState) Clone() feedtracker.FeatureState {
	o := *s
	if s.g != nil {
		o.g = s.g.clone()
	}
	return &o
}

// MarshalBinary is the state at a handoff: the length as two float32, the count
// of looks as a uint16 and the search mode as a byte (11 bytes), then the gated
// RCS if there is one.
func (s *attrState) MarshalBinary() ([]byte, error) {
	b := binary.LittleEndian.AppendUint32(nil, math.Float32bits(float32(s.l)))
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(s.pl)))
	b = binary.LittleEndian.AppendUint16(b, uint16(min(s.n, math.MaxUint16)))
	b = append(b, byte(s.kind))
	if s.g != nil {
		b = s.g.append(b)
	}
	return b, nil
}

func (a *Attr) Receive(b []byte) (feedtracker.FeatureState, error) {
	if len(b) < 11 {
		return nil, fmt.Errorf("hotstate: a length of %d bytes, not 11", len(b))
	}
	f := func(i int) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))) }
	s := &attrState{a: a, l: f(0), pl: f(1), n: int(binary.LittleEndian.Uint16(b[8:])), kind: wire.Kind(b[10])}
	if a.Gated != nil {
		g, err := a.Gated.read(b[11:])
		if err != nil {
			return nil, err
		}
		s.g = g
	}
	return s, nil
}
