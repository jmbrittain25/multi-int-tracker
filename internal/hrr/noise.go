package hrr

import (
	_ "embed"
	"encoding/json"
	"math"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// NoiseRules is a score of how much a look looks like noise, by hand-written
// rules on its features, 0 to 1: the share of the six rules below that hold.
// Each rule is something a person sees at once on a chip of noise: nothing
// stands out, nothing has a length, the chip is even. The thresholds lie
// between the 95th percentile of noise and the 5th of targets on the base
// recording, in all three modes alike.
func NoiseRules(l *Look) float64 {
	if l.Empty() {
		return 1
	}
	f := Extract(l)
	return Rules(l, &f)
}

// Rules is NoiseRules on features already extracted.
func Rules(l *Look, f *Features) float64 {
	held := 0
	for _, ok := range [...]bool{
		// 1. No length: what passes the threshold fits in one resolution cell.
		// Any target but the least, seen with some strength, reaches further.
		f.Extent <= 0.5*l.Res,
		// 2. At most one bright point: a real target has several parts that
		// reflect, even a car.
		f.AllPeaks <= 1,
		// 3. Nothing stands out of the chip: the strongest bin is less than
		// 8 dB above the mean of all bins. Noise that passed the threshold is
		// a little more of the same; a target stands 10 dB or more above its
		// chip.
		f.PeakToMean < 8,
		// 4. The strongest bin is weak: less than 9 dB above the mean noise.
		// The detection passed on energy summed over a whole detection cell,
		// not on a strong point.
		f.TopSNR < 9,
		// 5. The energy is not in one place: half or more of all that lies
		// above the noise is outside the bins that hold the target.
		f.Inside < 0.5,
		// 6. The chip is even: the entropy of the bins' shares of the power is
		// above 0.94 of its most, as it is for noise alone.
		f.Flatness > 0.94,
	} {
		if ok {
			held++
		}
	}
	return float64(held) / 6
}

// Logistic is a logistic regression over some of the features, one for each
// search mode: the probability of noise is 1/(1 + e^-z), with z = Intercept +
// Σ Coef·(x - Mean)/Scale. Features that are NaN are taken at Fill.
type Logistic struct {
	Names []string `json:"names"` // as Value takes them
	Modes [4]struct {
		Mean, Scale, Fill, Coef []float64
		Intercept               float64
		// Prior is the share of noise in the looks of the mode that it was
		// fitted on; see ProbAt to use it where noise is commoner or rarer.
		Prior float64
	} `json:"modes"` // by wire.Kind; Unknown uses Ground
	Fitted string `json:"fitted"` // on what
}

//go:embed models/noiseprob.json
var noiseJSON []byte

// NoiseModel is the logistic regression of NoiseProb, from models/noiseprob.json.
var NoiseModel = func() *Logistic {
	var m Logistic
	if err := json.Unmarshal(noiseJSON, &m); err != nil {
		panic("hrr: models/noiseprob.json: " + err.Error())
	}
	return &m
}()

// NoiseProb is the probability that a look is noise, by NoiseModel.
func NoiseProb(l *Look) float64 {
	if l.Empty() {
		return 1
	}
	f := Extract(l)
	return NoiseModel.Prob(l, &f)
}

// Prob is the probability of noise for features already extracted.
func (m *Logistic) Prob(l *Look, f *Features) float64 {
	k := l.Mode
	if k == wire.Unknown || int(k) >= len(m.Modes) {
		k = wire.Ground
	}
	c := &m.Modes[k]
	if len(c.Coef) != len(m.Names) {
		return 0.5
	}
	z := c.Intercept
	for i, n := range m.Names {
		x := Value(l, f, n)
		if math.IsNaN(x) {
			x = c.Fill[i]
		}
		z += c.Coef[i] * (x - c.Mean[i]) / c.Scale[i]
	}
	return 1 / (1 + math.Exp(-z))
}

// ProbAt is Prob where noise makes a share prior of the looks of the mode
// instead of the share Prior that the model was fitted on: the log odds move
// by logit(prior) − logit(Prior). With R noise detections for each true one,
// prior is R/(1+R).
func (m *Logistic) ProbAt(l *Look, f *Features, prior float64) float64 {
	p := m.Prob(l, f)
	k := l.Mode
	if k == wire.Unknown || int(k) >= len(m.Modes) {
		k = wire.Ground
	}
	fit := m.Modes[k].Prior
	if fit <= 0 || fit >= 1 || prior <= 0 || prior >= 1 || p <= 0 || p >= 1 {
		return p
	}
	z := math.Log(p/(1-p)) + math.Log(prior/(1-prior)) - math.Log(fit/(1-fit))
	return 1 / (1 + math.Exp(-z))
}

// Value is one feature by its name in FeatureNames, or "rules" for Rules;
// "log:name" is log(1 + max(0, x)), "sq:name" its square and "x:a*b" the
// product of two, so that a logistic regression can bend: noise is either
// very short or very even, targets lie between.
func Value(l *Look, f *Features, name string) float64 {
	switch {
	case strings.HasPrefix(name, "log:"):
		return math.Log1p(max(0, Value(l, f, name[4:])))
	case strings.HasPrefix(name, "sq:"):
		x := Value(l, f, name[3:])
		return x * x
	case strings.HasPrefix(name, "x:"):
		a, b, _ := strings.Cut(name[2:], "*")
		return Value(l, f, a) * Value(l, f, b)
	}
	switch name {
	case "rules":
		return Rules(l, f)
	case "extent_m":
		return f.Extent
	case "spread_m":
		return f.Spread
	case "min_length_m":
		return f.MinLength
	case "peaks":
		return float64(f.Peaks)
	case "all_peaks":
		return float64(f.AllPeaks)
	case "spacing_m":
		return f.Spacing
	case "span_m":
		return f.Span
	case "top_share":
		return f.TopShare
	case "fill":
		return f.Fill
	case "skew":
		return f.Skew
	case "kurtosis":
		return f.Kurtosis
	case "entropy":
		return f.Entropy
	case "symmetry":
		return f.Symmetry
	case "top_snr_db":
		return f.TopSNR
	case "peak_to_mean_db":
		return f.PeakToMean
	case "above_share":
		return f.AboveShare
	case "inside":
		return f.Inside
	case "flatness":
		return f.Flatness
	case "snr_db":
		return l.SNR
	case "rcs_dbsm":
		return l.RCS
	}
	return math.NaN()
}
