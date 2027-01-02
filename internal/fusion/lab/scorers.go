package lab

import (
	"fmt"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/gate"
)

// Scorers of noise for the gate in front of the hot path, by name:
//
//   - oracle: the truth, with a chosen share of noise caught and of true
//     detections lost (gate.Oracle), to see what a gate of that quality is worth;
//   - snr: what the radar already knows, the strength of the echo in each mode
//     (gate.SNR), fitted on a training recording;
//   - logistic: the fusion's flagging of false alarms (internal/fusion/gate.go):
//     strength, RCS, the shape of the profile, speed and the map, fitted on a
//     training recording;
//   - rules: the hand rules of internal/hrr (gate.Rules), calibrated for each
//     mode on a training recording;
//   - prob: the logistic regression of internal/hrr on the profile's features
//     (gate.Prob), fitted on the base recording, as it comes;
//   - cnn: the small network of internal/hrr/nn on the chip (gate.CNN), as it
//     comes.
var GateScorers = []string{"oracle", "snr", "logistic", "rules", "prob", "cnn"}

// Fitted lists the scorers that are fitted on a training recording.
var Fitted = []string{"snr", "logistic", "rules"}

// OracleSpec is the quality of the oracle.
type OracleSpec struct {
	Catch, Lose float64
	Seed        uint64
}

// NewScorer makes a scorer by name for a replay of r, fitted on train where it
// learns. It gives also what it learned, for the results.
func NewScorer(name string, r, train *Recording, o OracleSpec) (gate.Scorer, any, error) {
	switch name {
	case "oracle":
		noise := map[*feed.Detection]bool{}
		n, all := 0, 0
		for i := range r.Items {
			if d := r.Items[i].Detection; d != nil {
				all++
				if len(r.Items[i].Entities) == 0 {
					noise[d] = true
					n++
				}
			}
		}
		s := &gate.Oracle{IsNoise: func(d *feed.Detection) bool { return noise[d] }, Catch: o.Catch, Lose: o.Lose, Seed: o.Seed,
			Share: float64(n) / float64(max(1, all))}
		return s, s, nil
	case "snr":
		ds, y := train.labelled()
		s := gate.FitSNR(ds, y)
		return s, s, nil
	case "logistic":
		m := train.LearnGate()
		_, y := train.labelled()
		bad := 0
		for _, v := range y {
			if v {
				bad++
			}
		}
		s := &logistic{m: m, prior: float64(bad) / float64(max(1, len(y)))}
		return s, m, nil
	case "rules":
		ds, y := train.labelled()
		s := gate.Calibrate(gate.Rules{}, ds, y, 12)
		return s, s, nil
	case "prob":
		return gate.Prob{}, nil, nil
	case "cnn":
		s, err := gate.NewCNN()
		if err != nil {
			return nil, nil, err
		}
		return s, map[string]any{"version": s.M.Version, "trained_on": s.M.TrainedOn, "noise_share": s.M.TrainNoiseShare}, nil
	}
	return nil, nil, fmt.Errorf("no scorer %q; there are %s", name, strings.Join(GateScorers, ", "))
}

// labelled gives the detections and whether each is noise.
func (r *Recording) labelled() ([]*feed.Detection, []bool) {
	var ds []*feed.Detection
	var y []bool
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil {
			ds = append(ds, d)
			y = append(y, len(r.Items[i].Entities) == 0)
		}
	}
	return ds, y
}

// logistic is the fusion's gate as a scorer.
type logistic struct {
	m     *fusion.GateModel
	prior float64
}

func (s *logistic) Name() string                  { return "logistic" }
func (s *logistic) Prior(*feed.Detection) float64 { return s.prior }
func (s *logistic) Prob(d *feed.Detection) float64 {
	return s.m.Prob(fusion.GateFeatures(d, fusion.NewHit(d).Water))
}

// KeepTrue gives the threshold on a scorer's probability below which a share
// keep of the true detections of r lie: an operating point chosen on training
// data, the same for every ratio of noise.
func KeepTrue(s gate.Scorer, r *Recording, keep float64) float64 {
	var p []float64
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil && len(r.Items[i].Entities) > 0 {
			p = append(p, s.Prob(d))
		}
	}
	if len(p) == 0 {
		return 0.5
	}
	slices.Sort(p)
	return p[min(len(p)-1, int(keep*float64(len(p))))]
}
