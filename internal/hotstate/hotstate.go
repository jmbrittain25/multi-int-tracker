// Package hotstate holds ways to keep features of the HRR profile and RCS in the
// state of every track of the hot path, for the trade study of
// docs/hotpath/RCS.md. Each is a feedtracker.Features whose states can be
// copied (Clone, for the branches of the MHT) and sent at a handoff
// (MarshalBinary, with Receive on the Features).
//
// The ways differ in what they compare:
//
//   - rcs-off: the length from the spread of the profile, as fusion.Attributes
//     reads it, and no RCS;
//   - rcs-on: fusion.Attributes itself, RCS and that length: the reference;
//   - rcs-gated: that length, and RCS compared only with looks of a similar
//     geometry (Gated);
//   - length: the length from internal/hrr, as a belief over a grid of lengths
//     that takes the doubt of the aspect into account (Length);
//   - length-shape: that, and a few numbers of the shape of the profile;
//   - length-gated: that length, and RCS gated as in rcs-gated;
//   - learned: the embedding and class of a small network on the chip
//     (Learned, internal/hrr/nn).
//
// No way needs a library, and none calls out: everything is in the track.
package hotstate

import (
	"fmt"
	"math"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Names of the ways.
const (
	RCSOff      = "rcs-off"
	RCSOn       = "rcs-on"
	RCSGated    = "rcs-gated"
	LengthOnly  = "length"
	LengthShape = "length-shape"
	LengthGated = "length-gated"
	LearnedWay  = "learned"
)

// Ways lists them, in the order of the study.
var Ways = []string{RCSOff, RCSOn, RCSGated, LengthOnly, LengthShape, LengthGated, LearnedWay}

// New makes the Features of a way.
func New(way string) (feedtracker.Features, error) {
	switch way {
	case RCSOff:
		return NewAttr(false), nil
	case RCSOn:
		return fusion.NewAttributes(), nil
	case RCSGated:
		return NewAttr(true), nil
	case LengthOnly:
		return NewLength(false, false), nil
	case LengthShape:
		return NewLength(true, false), nil
	case LengthGated:
		return NewLength(false, true), nil
	case LearnedWay:
		return NewLearned()
	}
	return nil, fmt.Errorf("hotstate: no way %q; there are %v", way, Ways)
}

// Has says if a way is one of these.
func Has(way string) bool { return slices.Contains(Ways, way) }

// gauss is the log density of a normal deviate x of sigma sd.
func gauss(x, sd float64) float64 {
	z := x / sd
	return -0.5*z*z - math.Log(sd) - 0.9189385332046727
}

func clamp(x, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, x)) }

// population is what the radar sees of anything in one search mode, learned
// from all that tracks take: the mean and spread of one number.
type population struct{ n, s, s2 float64 }

func (p *population) add(x float64) { p.n, p.s, p.s2 = p.n+1, p.s+x, p.s2+x*x }

// stats starts from n0 looks of mean m0 and sigma sd0, and keeps the sigma at
// least least.
func (p *population) stats(n0, m0, sd0, least float64) (mean, sd float64) {
	n := p.n + n0
	mean = (p.s + n0*m0) / n
	sd = math.Sqrt(math.Max((p.s2+n0*(sd0*sd0+m0*m0))/n-mean*mean, least*least))
	return
}

// courseDeg is the course in degrees from north.
func courseDeg(course float64) float64 { return math.Mod(course*180/math.Pi+720, 360) }
