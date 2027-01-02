package multi

import (
	"encoding/json"
	"math"
)

// logit is a logistic model over features that are first standardised.
type logit struct {
	Names []string  `json:"names"`
	Mean  []float64 `json:"mean"`
	Scale []float64 `json:"scale"`
	Coef  []float64 `json:"coef"`
	Bias  float64   `json:"bias"`
	// Prior is the share of positives in what it was fit on: Same takes it off
	// to give a likelihood ratio.
	Prior float64 `json:"prior"`
	Fit   string  `json:"fit"` // what it was fit on
}

func (m *logit) score(f []float64) float64 {
	s := m.Bias
	for k, v := range f {
		if k >= len(m.Coef) {
			break
		}
		if math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		sc := 1.0
		if k < len(m.Scale) && m.Scale[k] > 0 {
			sc = m.Scale[k]
		}
		mu := 0.0
		if k < len(m.Mean) {
			mu = m.Mean[k]
		}
		s += m.Coef[k] * (v - mu) / sc
	}
	return s
}

func (m *logit) prob(f []float64) float64 { return 1 / (1 + math.Exp(-m.score(f))) }

// llr is the log likelihood ratio: the log odds less those of the prior.
func (m *logit) llr(f []float64) float64 {
	p := clamp(m.Prior, 1e-6, 1-1e-6)
	return m.score(f) - math.Log(p/(1-p))
}

// models holds what was fit on seed 3, by names such as noise_classic and
// same_single (scripts/multilook/fit_classic.py).
var models = map[string]*logit{}

func init() {
	var m map[string]*logit
	if err := json.Unmarshal(calibModels, &m); err != nil {
		panic("multi: calib/models.json: " + err.Error())
	}
	for k, v := range m {
		models[k] = v
	}
}

// model is the model of a name, or else of the second name, or one that says
// one in twenty of everything if neither was fit.
func model(name, or string) *logit {
	if m := models[name]; m != nil {
		return m
	}
	if m := models[or]; m != nil {
		return m
	}
	return &logit{Bias: -3, Prior: 0.05}
}

// aloneFeatures are what one look says of being noise, by itself.
func aloneFeatures(l *Look, t *Target) []float64 {
	if !t.OK {
		return []float64{max(t.PeakSNR, 0), 0, 1, 0, math.Log(0.1), 1, l.SNR}
	}
	res := l.Resolution
	if !(res > 0) {
		res = 2 * l.Bin
	}
	return []float64{
		t.PeakSNR,
		math.Log1p(float64(t.Inside)),
		t.Flat,
		math.Log1p(float64(t.Outside)),
		math.Log(t.Extent/res + 0.1),
		t.PeakShare,
		l.SNR,
	}
}

// aloneNames name aloneFeatures.
var aloneNames = []string{"peak_snr", "log_inside", "flat", "log_outside", "log_extent_res", "peak_share", "snr"}

// togetherNames name what a look says of being noise against the rest of its set.
var togetherNames = []string{"extent_z", "profile_corr", "has_profile", "rcs_z", "has_rcs", "log_n"}

// together compares look i with the rest of its set that look real by
// themselves: its extent against the fitted length and width at its aspect, its
// profile against the others near its aspect, and its RCS against the others in
// the same geometry.
func together(looks []Look, ts []Target, i int, f *fit, prof [][]float64, real []bool) []float64 {
	l, t := &looks[i], &ts[i]
	ez := 0.0
	if t.OK && f != nil && f.ok {
		e := max(f.predict(l), 1e-3)
		s := math.Sqrt(f.logVar(l, t) + sq(f.predictSigma(l)/e))
		ez = min(math.Abs(math.Log(t.Extent/e))/s, 8)
	} else if !t.OK {
		ez = 8
	}
	corr, hasCorr := 0.0, 0.0
	if prof != nil && prof[i] != nil {
		best := -1.0
		for j := range looks {
			if j == i || !real[j] || prof[j] == nil || math.Abs(angleDiff(looks[i].Folded(), looks[j].Folded())) > 20 {
				continue
			}
			best = max(best, corrShift(prof[i], prof[j], 3))
		}
		if best > -1 {
			corr, hasCorr = best, 1
		}
	}
	rz, hasR := 0.0, 0.0
	var d, w float64
	k := geoBin(l)
	for j := range looks {
		if j == i || !real[j] || geoBin(&looks[j]) != k {
			continue
		}
		d += looks[j].RCS
		w++
	}
	if w > 0 {
		s := math.Sqrt(sq(rcsModel.SameSD) + sq(l.RCSSigma) + sq(rcsModel.SameSD)/w)
		rz, hasR = min(math.Abs(l.RCS-d/w)/s, 8), 1
	}
	return []float64{ez, corr, hasCorr, rz, hasR, math.Log(float64(len(looks)))}
}

func angleDiff(a, b float64) float64 { return math.Mod(a-b+540, 360) - 180 }
