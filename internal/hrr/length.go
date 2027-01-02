package hrr

import (
	_ "embed"
	"encoding/json"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Shape is what the length model takes a search mode's targets to be, and how
// the radar sees their extent.
//
// The box model: a target of length L, width W and height H seen at aspect a
// and grazing g reaches along the line of sight over
//
//	P = (L|cos a| + W|sin a|) cos g + H sin g.
//
// W and H are taken as shares of L: W = Width·L, H = Height·L, so that
// P = L·G(a, g) with G = (|cos a| + Width|sin a|) cos g + Height sin g. Seen
// ends on (a = 0 or 180), G is about 1 and the extent gives the length; seen
// broadside (a = 90), G is Width·cos g and the extent gives the width, from
// which the length follows only as far as the share Width holds, which it does
// badly (WidthSD).
//
// The radar sees less than P, as the ends of a target often lie below the
// noise, the more so the weaker the target: on average the measured Extent is
// Seen(SNR)·Facing(a)·P, with a standard deviation of
// √(Floor² + (Spread(SNR)·P)²). Seen and Spread are tables over the
// detection's SNR in dB, Facing over the aspect folded to 0 to 90 degrees
// (ends on, the near end hides less or more of the rest than from the side):
// at the knots SNR and Aspect, straight lines between them, the ends held
// beyond. Without an aspect Facing is 1.
type Shape struct {
	Width, WidthSD   float64 // W/L and its spread among targets
	Height, HeightSD float64 // H/L and its spread
	SNR              []float64
	Seen, Spread     []float64 // at the knots SNR
	Aspect, Facing   []float64
	Floor            float64 // metres
	// Least is the least P, metres, that the variance of an extent is taken at:
	// an extent of nothing may be a small target or a weak large one.
	Least float64
}

// at reads a table at the SNR x.
func (s *Shape) at(t []float64, x float64) float64 { return table(s.SNR, t, x) }

// facing reads Facing at an aspect in degrees, 1 if the aspect is NaN.
func (s *Shape) facing(a float64) float64 {
	if math.IsNaN(a) {
		return 1
	}
	if a > 90 {
		a = 180 - a
	}
	return table(s.Aspect, s.Facing, a)
}

// table reads t at x between knots k.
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

// Model holds a Shape for each search mode, by wire.Kind.
type Model struct {
	Shapes [4]Shape
	Fitted string // on what
}

//go:embed models/length.json
var lengthJSON []byte

// Default is the model fitted on the base recording, from models/length.json.
var Default = func() Model {
	var m Model
	if err := json.Unmarshal(lengthJSON, &m); err != nil {
		panic("hrr: models/length.json: " + err.Error())
	}
	return m
}()

func (m *Model) shape(k wire.Kind) *Shape {
	if int(k) >= len(m.Shapes) || k == wire.Unknown {
		return &m.Shapes[wire.Ground]
	}
	return &m.Shapes[k]
}

// Projection is G(a, g) of the box model for a mode: the extent along the line
// of sight of a target of unit length. a and g are degrees.
func (m *Model) Projection(mode wire.Kind, a, g float64) float64 {
	s := m.shape(mode)
	sa, ca := math.Sincos(a * math.Pi / 180)
	sg, cg := math.Sincos(g * math.Pi / 180)
	return (math.Abs(ca)+s.Width*math.Abs(sa))*cg + s.Height*math.Abs(sg)
}

// Gain is Seen·Facing at a look's SNR and aspect: how much of P the extent
// holds. A tracker that
// keeps the length in its state can take the extent as a measurement of it,
// Extent = Gain·G(a, g)·L, with ExtentVar as its variance.
func (m *Model) Gain(l *Look) float64 {
	s := m.shape(l.Mode)
	return s.at(s.Seen, l.SNR) * s.facing(l.Aspect)
}

// extentVar is the variance of a measured extent e, taking P near e/Gain.
func (m *Model) extentVar(l *Look, e float64) float64 {
	s := m.shape(l.Mode)
	p := max(e/m.Gain(l), s.Least)
	sd := s.at(s.Spread, l.SNR) * p
	return s.Floor*s.Floor + sd*sd
}

// length reads the length from an extent e with variance v at aspect a in
// degrees; with a NaN, the least length that the extent needs (see MinLength). The variance adds what the doubt of the
// aspect (l.AspectSD) and of the shares Width and Height do to G.
func (m *Model) length(l *Look, e, v, a float64) (float64, float64) {
	s := m.shape(l.Mode)
	seen := s.at(s.Seen, l.SNR) * s.facing(a)
	sg, cg := math.Sincos(l.Grazing * math.Pi / 180)
	sg = math.Abs(sg)
	if math.IsNaN(a) {
		// A bound: the most that a look seldom shows of a target, its share
		// at the aspect that shows the most of it plus two spreads, and G at
		// its largest, where tan a = Width: √(1 + Width²) cos g + Height sin g.
		most := 0.0
		for _, f := range s.Facing {
			most = max(most, f)
		}
		seen = s.at(s.Seen, l.SNR)*max(1, most) + 2*s.at(s.Spread, l.SNR)
		g := math.Hypot(1, s.Width)*cg + s.Height*sg
		return e / (seen * g), v / (seen * seen * g * g)
	}
	sa, ca := math.Sincos(a * math.Pi / 180)
	sa = math.Abs(sa)
	g := (math.Abs(ca)+s.Width*sa)*cg + s.Height*sg
	L := e / (seen * g)
	// dG/da, per radian; a in 0 to 180, so sin a is not below 0.
	da := (-math.Copysign(sa, ca) + s.Width*ca) * cg
	sd := l.AspectSD * math.Pi / 180
	vg := da*da*sd*sd + sa*sa*cg*cg*s.WidthSD*s.WidthSD + sg*sg*s.HeightSD*s.HeightSD
	return L, v/(seen*seen*g*g) + L*L*vg/(g*g)
}
