package fusion

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Attributes are RCS and length as two more dimensions of the state of a track,
// each with its variance, as a classic feature-aided tracker keeps them. There is
// no library: a detection is compared with what the track has seen itself, and
// with what the radar sees of anything in its search mode, which is learned on
// the way. It is the cheapest way to features on the hot path, and it cannot be
// misled by a wrong library. It knows less: one strength and one length, the
// same from every side, where the library knows each class from each side.
type Attributes struct {
	// RCSNoise is one sigma of single looks around the level of the track, from
	// whatever side, in dB.
	RCSNoise float64
	// RCSDrift is how much the level may change from one look to the next, in dB².
	RCSDrift float64
	// Weight of a comparison, and its limits.
	Weight, Least, Most float64
	// What any detection of a search mode looks like: learned from all that tracks
	// take.
	pop [4]population
}

type population struct{ n, rcs, rcs2, ext, ext2 float64 }

// mean and sd of the strength and of the log of the extent.
func (p *population) stats() (rm, rs, em, es float64) {
	// Some looks of a wide spread to start from.
	const n0, r0, rs0, e0, es0 = 20, 20, 12, 2.5, 1.5
	n := p.n + n0
	rm = (p.rcs + n0*r0) / n
	rs = math.Sqrt(max((p.rcs2+n0*(rs0*rs0+r0*r0))/n-rm*rm, 4))
	em = (p.ext + n0*e0) / n
	es = math.Sqrt(max((p.ext2+n0*(es0*es0+e0*e0))/n-em*em, 0.04))
	return
}

// NewAttributes has noise and limits that are fixed by judgement, not learned.
func NewAttributes() *Attributes {
	return &Attributes{RCSNoise: 5, RCSDrift: 0.5, Weight: 1, Least: -12, Most: 6}
}

func (a *Attributes) New() feedtracker.FeatureState { return &attrState{a: a} }

// attrState is the part of a track: the level of its RCS and the log of its
// length, each with a variance.
type attrState struct {
	a          *Attributes
	r, pr      float64 // dBsm
	l, pl      float64 // log metres
	n, lengths int
	kind       wire.Kind // of the search mode that saw it last
}

// attrLook is what one detection says: strength and, if the profile shows it,
// the extent along the line of sight, as a log with its sigma, and how much of
// the length that line sees.
type attrLook struct {
	kind        wire.Kind
	rcs, rcsVar float64
	ext, extSD  float64 // log metres
	seen        float64 // log of the share of the length that lies along the line
	hasExtent   bool
}

func (a *Attributes) look(d *feed.Detection, course, sigma float64) attrLook {
	o := attrLook{kind: wire.ParseKind(d.Mode), rcs: d.RCS, rcsVar: a.RCSNoise*a.RCSNoise + d.RCSSigma*d.RCSSigma}
	l := Prepare(d, course, math.Min(sigma, 2))
	if len(l.Sigma) == 0 {
		return o
	}
	var s, m, m2 float64
	for i, v := range l.Sigma {
		if v > 4*l.Noise {
			c := v - l.Noise
			x := float64(i) * l.Bin
			s, m, m2 = s+c, m+c*x, m2+c*x*x
		}
	}
	if s <= 0 {
		return o
	}
	res := d.HRR.Resolution
	if res <= 0 {
		res = 2 * l.Bin
	}
	v := m2/s - (m/s)*(m/s) - (res/2.355)*(res/2.355)
	ext := math.Sqrt(12 * max(v, 0))
	ext = max(ext, res/2)
	// A box whose width is a fifth of its length, its height a fifth too.
	sa, ca := math.Sincos(l.Az * math.Pi / 180)
	se, ce := math.Sincos(l.El * math.Pi / 180)
	g := (math.Abs(ca)+0.2*math.Abs(sa))*ce + 0.2*math.Abs(se)
	// Course doubt: the share seen is unsure too.
	o.ext, o.extSD, o.seen, o.hasExtent = math.Log(ext), 0.25+res/ext+math.Min(l.Doubt/60, 1), math.Log(g), true
	return o
}

func (s *attrState) Compare(d *feed.Detection, course, sigma float64) float64 {
	if s.n == 0 {
		return 0
	}
	z := s.a.look(d, course, sigma)
	rm, rsd, em, esd := s.a.pop[z.kind].stats()
	// Against anything: the spread of single looks in the search mode, which
	// holds the noise of a look already.
	v := gauss(z.rcs-s.r, math.Sqrt(s.pr+z.rcsVar+s.a.RCSDrift)) - gauss(z.rcs-rm, rsd)
	if z.hasExtent && s.lengths > 0 {
		v += gauss(z.ext-z.seen-s.l, math.Sqrt(s.pl+z.extSD*z.extSD)) - gauss(z.ext-z.seen-em, esd)
	}
	return clamp(s.a.Weight*v, s.a.Least, s.a.Most)
}

func (s *attrState) Take(d *feed.Detection, course, sigma float64) {
	z := s.a.look(d, course, sigma)
	s.kind = z.kind
	p := &s.a.pop[z.kind]
	p.n++
	p.rcs, p.rcs2 = p.rcs+z.rcs, p.rcs2+z.rcs*z.rcs
	if s.n == 0 {
		s.r, s.pr = z.rcs, z.rcsVar
	} else {
		pr := s.pr + s.a.RCSDrift
		k := pr / (pr + z.rcsVar)
		s.r, s.pr = s.r+k*(z.rcs-s.r), (1-k)*pr
	}
	s.n++
	if !z.hasExtent {
		return
	}
	x := z.ext - z.seen
	p.ext, p.ext2 = p.ext+x, p.ext2+x*x
	if s.lengths == 0 {
		s.l, s.pl = x, z.extSD*z.extSD+0.25
	} else {
		k := s.pl / (s.pl + z.extSD*z.extSD)
		s.l, s.pl = s.l+k*(x-s.l), (1-k)*s.pl
	}
	s.lengths++
}

func (s *attrState) Alike(o feedtracker.FeatureState) float64 {
	b, ok := o.(*attrState)
	if !ok || s.n == 0 || b.n == 0 {
		return 0
	}
	_, rsd, _, esd := s.a.pop[s.kind].stats()
	v := gauss(s.r-b.r, math.Sqrt(s.pr+b.pr+2*s.a.RCSDrift)) - gauss(s.r-b.r, math.Sqrt(2)*rsd)
	if s.lengths > 0 && b.lengths > 0 {
		v += gauss(s.l-b.l, math.Sqrt(s.pl+b.pl)) - gauss(s.l-b.l, math.Sqrt(2)*esd)
	}
	return clamp(s.a.Weight*v, s.a.Least, s.a.Most)
}

func (s *attrState) Join(o feedtracker.FeatureState) {
	b, ok := o.(*attrState)
	if !ok || b.n == 0 {
		return
	}
	if s.n == 0 {
		*s = *b
		return
	}
	s.r, s.pr = fuse1(s.r, s.pr, b.r, b.pr)
	s.n += b.n
	if b.lengths > 0 {
		if s.lengths == 0 {
			s.l, s.pl = b.l, b.pl
		} else {
			s.l, s.pl = fuse1(s.l, s.pl, b.l, b.pl)
		}
		s.lengths += b.lengths
	}
}

func fuse1(a, pa, b, pb float64) (float64, float64) {
	w := pb / (pa + pb)
	return w*a + (1-w)*b, pa * pb / (pa + pb)
}

// Say gives classes by length alone, from the published sizes of the classes:
// attributes know no more of what a class looks like.
func (s *attrState) Say() ([]feed.Guess, float64, float64) {
	if s.lengths == 0 {
		return nil, 0, 0
	}
	e := NewEvidence()
	sd := math.Sqrt(s.pl + 0.01)
	for i, c := range Cells {
		e[i] = gauss(math.Log(c.Length)-s.l, sd)
		// The search mode that saw it says which domain it is in.
		if k := &Classes[c.Class]; s.kind != wire.Unknown && k.ID != Other && k.Kind != s.kind && k.Also != s.kind {
			e[i] -= 5
		}
	}
	b := e.Beliefs(logPrior)
	length := math.Exp(s.l)
	return b.Guesses(), round(length, 1), round(length*math.Sqrt(s.pl), 1)
}

// MarshalBinary is the state at a handoff: four float32, two counts and the
// search mode.
func (s *attrState) MarshalBinary() ([]byte, error) {
	var b []byte
	for _, v := range [4]float64{s.r, s.pr, s.l, s.pl} {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(v)))
	}
	b = binary.LittleEndian.AppendUint16(b, uint16(min(s.n, math.MaxUint16)))
	b = binary.LittleEndian.AppendUint16(b, uint16(min(s.lengths, math.MaxUint16)))
	return append(b, byte(s.kind)), nil
}

func (a *Attributes) Receive(b []byte) (feedtracker.FeatureState, error) {
	if len(b) != 21 {
		return nil, fmt.Errorf("attributes of %d bytes, not 21", len(b))
	}
	f := func(i int) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))) }
	return &attrState{a: a, r: f(0), pr: f(1), l: f(2), pl: f(3), n: int(binary.LittleEndian.Uint16(b[16:])), lengths: int(binary.LittleEndian.Uint16(b[18:])), kind: wire.Kind(b[20])}, nil
}

// Clone copies the state, for the branches of a tracker that keeps several
// hypotheses.
func (s *attrState) Clone() feedtracker.FeatureState {
	o := *s
	return &o
}
