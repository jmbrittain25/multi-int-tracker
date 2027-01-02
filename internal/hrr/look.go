// Package hrr reads the high range resolution profile of one radar detection
// and measures what it says about the target: how long it is along the line of
// sight, how its bright parts lie, how its energy is spread, and whether it is
// noise at all. Everything here uses one look alone and is cheap, so that a
// tracker can use it on the hot path; the measures come with variances, so that
// they can be taken as measurements. docs/hotpath/EXTRACT.md says the same for
// people, with the formulas and how well each does.
//
// A profile is power by range, nearest to the radar first, in bins closer than
// the resolution. Here it is read in linear power (m² on the profile's scale)
// against the mean noise of one bin.
package hrr

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Look is one detection's profile made ready for measuring.
type Look struct {
	Power []float64 // in each bin, linear, nearest to the radar first
	Noise float64   // mean power of noise in one bin, linear
	Bin   float64   // metres between bins
	Res   float64   // metres of range resolution: the half-power width of a point
	// First and Last are the bins that hold the target, as Target finds them.
	// Top is the strongest bin. All are -1 without a profile.
	First, Last, Top int
	// Aspect is degrees between the target's heading and the line from the
	// target to the radar, 0 to 180: 0 sees the bow. NaN if unknown.
	Aspect float64
	// AspectSD is one sigma of Aspect, degrees. Prepare leaves it 0; a tracker
	// sets it from the doubt of its course.
	AspectSD float64
	Grazing  float64 // degrees, the radar's elevation seen from the target
	Mode     wire.Kind
	SNR      float64 // dB
	RCS      float64 // dBsm
	RCSSigma float64 // dB
}

// Empty says if the look has no profile to measure.
func (l *Look) Empty() bool { return l.First < 0 }

// Prepare reads a detection's profile. aspect is in degrees as Look says, NaN if
// the heading is unknown; grazing in degrees, usually d.Grazing.
func Prepare(d *feed.Detection, aspect, grazing float64) Look {
	l := Look{
		Noise: math.Pow(10, d.HRR.Noise/10), Bin: d.HRR.BinSpacing, Res: d.HRR.Resolution,
		First: -1, Last: -1, Top: -1, Aspect: fold(aspect), Grazing: grazing,
		Mode: wire.ParseKind(d.Mode), SNR: d.SNR, RCS: d.RCS, RCSSigma: d.RCSSigma,
	}
	if len(d.HRR.Profile) == 0 || l.Bin <= 0 {
		return l
	}
	if l.Res <= 0 {
		l.Res = 1.8 * l.Bin
	}
	l.Power = make([]float64, len(d.HRR.Profile))
	const k = math.Ln10 / 10
	for i, v := range d.HRR.Profile {
		l.Power[i] = math.Exp(k * float64(v))
	}
	l.First, l.Last, l.Top = Target(l.Power, l.Noise, math.Ceil(Gap(l.Mode, l.RCS)/l.Bin))
	return l
}

// fold brings an angle in degrees to 0 to 180, as front and back of a side are
// the same aspect: 190 is 170.
func fold(a float64) float64 {
	if math.IsNaN(a) || math.IsInf(a, 0) {
		return math.NaN()
	}
	a = math.Mod(math.Abs(a), 360)
	if a > 180 {
		a = 360 - a
	}
	return a
}

// Above is how many times the mean noise a bin must hold to count as the
// target's: noise alone passes 4.6 times its mean once in ten thousand bins when
// three intervals are averaged, as the radar of the simulator does.
const Above = 4.6

// Sidelobes is how far below the peak, as a ratio of power, a bin must not be
// to count: the window's side lobes lie 35 dB down, so 30 dB keeps clear of
// them.
const Sidelobes = 1e-3

// modeGap is the metres without an echo that may lie within one target, by
// search mode: parts of a vehicle lie close, decks of a ship far apart.
var modeGap = [4]float64{wire.Unknown: 4, wire.Ground: 4, wire.Maritime: 60, wire.Air: 15}

// Gap is the longest run of metres without an echo that Target steps across.
// Strong returns come from long targets, whose parts lie further apart: a
// quarter of the length that the strength suggests (2.2 √RCS m, as ships go),
// up to 60 m.
func Gap(mode wire.Kind, rcs float64) float64 {
	g := modeGap[0]
	if int(mode) < len(modeGap) {
		g = modeGap[mode]
	}
	likely := min(300, 2.2*math.Sqrt(math.Pow(10, rcs/10)))
	return max(g, min(60, likely/4))
}

// Target finds the bins that hold the target: around the strongest, all those
// above Above times the noise and above the side lobes, across gaps of up to gap
// bins. This is how the radar itself places the target.
func Target(p []float64, noise, gap float64) (first, last, top int) {
	if len(p) == 0 {
		return -1, -1, -1
	}
	for i, v := range p {
		if v > p[top] {
			top = i
		}
	}
	least := max(Above*noise, p[top]*Sidelobes)
	g := int(gap)
	first, last = top, top
	for i := top - 1; i >= 0 && first-i <= g; i-- {
		if p[i] > least {
			first = i
		}
	}
	for i := top + 1; i < len(p) && i-last <= g; i++ {
		if p[i] > least {
			last = i
		}
	}
	return first, last, top
}

// Centroid is the bin at the middle of the target's energy above noise, between
// First and Last; -1 without a profile.
func (l *Look) Centroid() float64 {
	if l.Empty() {
		return -1
	}
	s, m := 0.0, 0.0
	for i := l.First; i <= l.Last; i++ {
		c := max(0, l.Power[i]-l.Noise)
		s, m = s+c, m+c*float64(i)
	}
	if s <= 0 {
		return float64(l.Top)
	}
	return m / s
}
