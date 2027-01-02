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
// badly (WidthSD). The radar sees less than P, as the ends of a target often lie
// below the noise: on average the measured Extent is Seen·P + Bias, with a
// spread that grows with P.
type Shape struct {
	Width, WidthSD   float64 // W/L and its spread among targets
	Height, HeightSD float64 // H/L and its spread
	Seen             float64 // share of P that Extent holds, on average
	Bias             float64 // metres added to Extent, on average
	// One sigma of Extent about Seen·P + Bias: √(Floor² + (Grow·P)²), metres.
	Floor, Grow float64
}

// Model holds a Shape for each search mode, by wire.Kind.
type Model struct {
	Shapes [4]Shape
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

// extentVar is the variance of a measured extent e about what the model
// expects, taking e as near Seen·P + Bias.
func (m *Model) extentVar(l *Look, e float64) float64 {
	s := m.shape(l.Mode)
	p := max(0, e-s.Bias) / s.Seen
	return s.Floor*s.Floor + s.Grow*s.Grow*p*p + l.Res*l.Res/12
}

// length reads the length from an extent e with variance v at aspect a
// (degrees; NaN for the aspect that shows the most, which gives the least
// length that the extent needs). The variance adds what the doubt of the
// aspect (l.AspectSD) and of the shares Width and Height do to G.
func (m *Model) length(l *Look, e, v, a float64) (float64, float64) {
	s := m.shape(l.Mode)
	sg, cg := math.Sincos(l.Grazing * math.Pi / 180)
	sg = math.Abs(sg)
	seen := max(0, e-s.Bias) / s.Seen
	if math.IsNaN(a) {
		// G is largest at tan a = Width: √(1 + Width²) cos g + Height sin g.
		g := math.Hypot(1, s.Width)*cg + s.Height*sg
		L := seen / g
		return L, v / (s.Seen * s.Seen * g * g)
	}
	sa, ca := math.Sincos(a * math.Pi / 180)
	sa = math.Abs(sa)
	g := (math.Abs(ca)+s.Width*sa)*cg + s.Height*sg
	L := seen / g
	// dG/da, per radian; a in 0 to 180, so sin a is not below 0.
	da := (-math.Copysign(sa, ca) + s.Width*ca*math.Copysign(1, sa)) * cg
	sd := l.AspectSD * math.Pi / 180
	vg := da*da*sd*sd + sa*sa*cg*cg*s.WidthSD*s.WidthSD + sg*sg*s.HeightSD*s.HeightSD
	return L, v/(s.Seen*s.Seen*g*g) + L*L*vg/(g*g)
}
