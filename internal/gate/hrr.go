package gate

import (
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/models"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/nn"
)

// The scorers of internal/hrr, which read the range profile of one look
// (docs/hotpath/EXTRACT.md). A gate knows no track, so the aspect is unknown.

// Rules are the hand rules of hrr.NoiseRules: the share of six signs of noise
// that a look shows, 0 to 1. It is no probability; Calibrate makes one.
type Rules struct{}

func (Rules) Name() string { return "rules" }

func (Rules) Prob(d *feed.Detection) float64 {
	l := hrr.Prepare(d, math.NaN(), d.Grazing)
	return hrr.NoiseRules(&l)
}

// Prob is hrr.NoiseProb: a logistic regression for each search mode on the
// features of the profile, fitted on the base recording.
type Prob struct{}

func (Prob) Name() string { return "prob" }

func (Prob) Prob(d *feed.Detection) float64 {
	l := hrr.Prepare(d, math.NaN(), d.Grazing)
	return hrr.NoiseProb(&l)
}

// probPriors are the shares of noise of each mode that hrr's noiseprob.json
// was fitted at ("Prior" of each mode there; a test holds them to it).
var probPriors = map[string]float64{"ground": 0.008339, "maritime": 0.0023, "air": 0.290402}

// Prior is the share of noise of the mode of d in the data of the fit.
func (Prob) Prior(d *feed.Detection) float64 {
	if p, ok := probPriors[d.Mode]; ok {
		return p
	}
	return probPriors["ground"]
}

// Calibrated turns the score of another scorer into a probability: the share
// of noise, in the data it was fitted on, among the looks of the same search
// mode whose score fell into the same bin of [0, 1].
type Calibrated struct {
	Raw  Scorer `json:"-"`
	Of   string `json:"of"`
	Bins int    `json:"bins"`
	// Modes holds for each mode the share of noise in each bin, and Shares the
	// share of noise of the mode.
	Modes  map[string][]float64 `json:"modes"`
	Shares map[string]float64   `json:"priors"`
}

// Calibrate fits a Calibrated on detections with known answers. bins is the
// number of bins (20 if 0); the share of each bin is pulled towards that of
// its mode as if two more looks of that share were in it.
func Calibrate(raw Scorer, ds []*feed.Detection, noise []bool, bins int) *Calibrated {
	if bins <= 0 {
		bins = 20
	}
	c := &Calibrated{Raw: raw, Of: raw.Name(), Bins: bins, Modes: map[string][]float64{}, Shares: map[string]float64{}}
	type count struct{ n, bad []float64 }
	counts := map[string]*count{}
	all, bad := map[string]float64{}, map[string]float64{}
	for i, d := range ds {
		k := counts[d.Mode]
		if k == nil {
			k = &count{make([]float64, bins), make([]float64, bins)}
			counts[d.Mode] = k
		}
		b := c.bin(raw.Prob(d))
		k.n[b]++
		all[d.Mode]++
		if noise[i] {
			k.bad[b]++
			bad[d.Mode]++
		}
	}
	for m, k := range counts {
		share := bad[m] / all[m]
		c.Shares[m] = share
		v := make([]float64, bins)
		for b := range v {
			v[b] = (k.bad[b] + 2*share) / (k.n[b] + 2)
		}
		c.Modes[m] = v
	}
	return c
}

func (c *Calibrated) bin(s float64) int { return min(max(int(s*float64(c.Bins)), 0), c.Bins-1) }

func (c *Calibrated) Name() string { return c.Of }

func (c *Calibrated) Prob(d *feed.Detection) float64 {
	v, ok := c.Modes[d.Mode]
	if !ok {
		return 0.5
	}
	return v[c.bin(c.Raw.Prob(d))]
}

// Prior is the share of noise of the mode of d in the data of the fit.
func (c *Calibrated) Prior(d *feed.Detection) float64 { return c.Shares[d.Mode] }

// CNN is the small network of internal/hrr/nn on the chip of one look, in its
// base form (no aspect). Its probability of noise is calibrated for even odds:
// its prior is one half.
type CNN struct{ M *nn.Model }

// NewCNN loads the network that ships with the program.
func NewCNN() (*CNN, error) {
	m, err := nn.Named(models.Default)
	if err != nil {
		return nil, err
	}
	if m.Variant != "base" {
		return nil, fmt.Errorf("gate: the network %s needs the aspect, which a gate does not know", m.Version)
	}
	return &CNN{m}, nil
}

func (c *CNN) Name() string { return "cnn " + c.M.Version }

func (c *CNN) Prob(d *feed.Detection) float64 {
	l := hrr.Prepare(d, math.NaN(), d.Grazing)
	return float64(c.M.Run(hrr.Chip(&l), hrr.Side(&l)).NoiseProb)
}

// Prior is one half: the network is calibrated for even odds.
func (c *CNN) Prior(*feed.Detection) float64 { return 0.5 }
