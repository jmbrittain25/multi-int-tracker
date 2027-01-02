// Package multi reads many radar looks at one candidate entity together: over a
// pass of a satellite or a window of time, from different sides. What one look
// cannot tell, such as the true length and width, or whether the profiles agree
// with each other as those of one object should, a set of looks can.
//
// It runs in the fusion, beside the tracker, with no limit of latency. The
// single-look extractors of the hot path are in the package above (internal/hrr).
package multi

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Look is one radar detection, ready to be read with others.
type Look struct {
	ID     string
	T      float64 // seconds since 1970, when it was measured
	Sensor string
	Dwell  string
	// Aspect is where the radar lies as seen from the target, degrees from the
	// nose to the right side (0 to 360), by the course of the track. AspectSigma
	// is one sigma of it, from the doubt of that course.
	Aspect, AspectSigma float64
	Grazing             float64 // degrees above the ground, from the target to the radar
	Bandwidth           float64 // Hz
	Bin                 float64 // metres between bins
	Resolution          float64 // metres
	Noise               float64 // mean noise in one bin, m²
	Power               []float64
	RefBin              float64 // the bin at the measured range
	RCS, RCSSigma       float64 // dBsm, dB
	SNR                 float64 // dB
	RangeRate           float64 // m/s, positive away from the radar
	RateSigma           float64
	Mode                string // ground, maritime or air: what the radar searched for
	Lon, Lat            float64
}

// FromDetection reads a detection whose target heads along courseDeg (from
// north, clockwise), known to within sigmaDeg.
func FromDetection(d *feed.Detection, courseDeg, sigmaDeg float64) Look {
	l := Look{
		ID: d.ID, T: float64(d.Collected.UnixMilli()) / 1000, Sensor: d.Sensor, Dwell: d.Dwell,
		Aspect: math.Mod(d.LookBearing-courseDeg+720, 360), AspectSigma: sigmaDeg, Grazing: d.Grazing,
		Bandwidth: d.HRR.Bandwidth, Bin: d.HRR.BinSpacing, Resolution: d.HRR.Resolution,
		Noise: math.Pow(10, d.HRR.Noise/10), RefBin: d.HRR.RefBin, RCS: d.RCS, RCSSigma: d.RCSSigma,
		SNR: d.SNR, RangeRate: d.RangeRate, RateSigma: d.RateSigma, Mode: d.Mode,
		Lon: d.Position.Lon, Lat: d.Position.Lat,
	}
	l.Power = make([]float64, len(d.HRR.Profile))
	for i, v := range d.HRR.Profile {
		l.Power[i] = math.Pow(10, float64(v)/10)
	}
	return l
}

// Folded is the aspect from 0 (nose) to 180 (tail): the right side mirrors the left.
func (l *Look) Folded() float64 {
	a := math.Mod(l.Aspect+360, 360)
	if a > 180 {
		a = 360 - a
	}
	return a
}

// Summary is what a set of looks says of the entity behind it. A value that the
// looks do not give is NaN (numbers) or nil (slices).
type Summary struct {
	N     int     // looks used
	Span  float64 // degrees of folded aspect that they cover
	Sides int     // different sides, 10 degrees apart

	Length, LengthSigma float64 // metres
	Width, WidthSigma   float64

	// ClassLL is the log likelihood of the looks for each class, in the order of
	// class.All: not a posterior, so that the fusion adds its own prior.
	ClassLL []float64
	// Embedding stands for the individual, for comparing two sets; only the
	// extractor that made it can compare it (Extractor.Same).
	Embedding []float32
	// NoiseProb is the probability that each look, in the order given, is a
	// false alarm, judged with the others of the set.
	NoiseProb []float64
	// Extra holds numbers of one extractor that others need not know, by name.
	Extra map[string]float64
}

// Extractor reads sets of looks. Implementations are safe for use by many goroutines.
type Extractor interface {
	Name() string
	// Summarize reads a set of looks at what is taken to be one entity, in time order.
	Summarize(looks []Look) Summary
	// Same is the log likelihood ratio that two summaries are of one entity rather
	// than of two, positive for one. Both came from this extractor. Differences of
	// class count too; the fusion limits what features may say.
	Same(a, b *Summary) float64
}

// Classes are the IDs in the order of Summary.ClassLL.
func Classes() []string {
	o := make([]string, len(class.All))
	for i, c := range class.All {
		o[i] = c.ID
	}
	return o
}

// Empty is a summary that says nothing, for n looks.
func Empty(n int) Summary {
	nan := math.NaN()
	return Summary{N: n, Length: nan, LengthSigma: nan, Width: nan, WidthSigma: nan}
}
