// Package gate looks at each radar detection before the tracker does and
// decides what the tracker hears of it. A Scorer says how likely a detection is
// noise (a false alarm, clutter, a sea spike), from the detection alone: its
// strength, its range profile (HRR), its speed. A policy then drops it, or passes
// it on with a weight, or both.
//
// In the distributed production tracker the gate belongs in the pod that routes
// detections to the tracking groups, before any of them: what it drops never
// costs a tracker anything, and it needs no track. It is a pure function of one
// detection, so it is deterministic and easy to build again in C++.
package gate

import (
	"fmt"
	"math"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Scorer says how likely a detection is noise.
type Scorer interface {
	Name() string
	// Prob is the probability that d is noise, from d alone. A calibrated scorer
	// gives the share of noise among the detections that it gives this number to,
	// at the share of noise of the data it was fitted on (its prior).
	Prob(d *feed.Detection) float64
}

// Priored is a Scorer that knows the share of noise it was fitted on, for
// detections like d: a scorer fitted for each search mode on its own has the
// share of that mode.
type Priored interface {
	Prior(d *feed.Detection) float64
}

// Policies.
const (
	// Drop drops what is more likely noise than the threshold. The tracker never
	// sees it: it costs nothing, and a true detection so dropped is lost.
	Drop = "drop"
	// Soft keeps everything, and hands the tracker the log likelihood ratio of
	// target against noise, which the tracker adds to every use of the
	// detection. Nothing is lost, and nothing is saved.
	Soft = "soft"
	// Hybrid drops only what is very surely noise, above the threshold (0.99 if
	// not set), and is soft for the rest.
	Hybrid = "hybrid"
)

// Policies lists them.
var Policies = []string{Drop, Soft, Hybrid}

// Gate is one scorer with one policy.
type Gate struct {
	Scorer Scorer
	Policy string
	// Threshold: Drop drops above it (0.5 if not set); Hybrid drops above it
	// (0.99 if not set).
	Threshold float64
	// Prior is the share of noise of the data that the scorer was fitted on. If
	// zero, that of the scorer (Priored) for each detection, else 0.5.
	Prior float64
	// Most is the largest size of a ratio either way, in nats: no single look
	// should decide alone (10 if not set).
	Most float64
	// Here, if set, is the share of noise where the gate runs. What the scorer
	// says is then brought from its prior to this share before it is held
	// against the threshold, which is then a probability of noise here.
	Here float64
}

// Verdict is what the gate says of one detection.
type Verdict struct {
	Prob float64 // that it is noise
	Keep bool
	// LLR is the log likelihood ratio of target against noise that the tracker
	// is given, zero if the policy gives none.
	LLR float64
}

// Check says whether the gate is set up right.
func (g *Gate) Check() error {
	if g.Scorer == nil {
		return fmt.Errorf("gate: no scorer")
	}
	switch g.Policy {
	case Drop, Soft, Hybrid:
	default:
		return fmt.Errorf("gate: no policy %q; there are %s", g.Policy, strings.Join(Policies, ", "))
	}
	if g.Threshold < 0 || g.Threshold > 1 || g.Prior < 0 || g.Prior >= 1 {
		return fmt.Errorf("gate: threshold %g and prior %g must lie between 0 and 1", g.Threshold, g.Prior)
	}
	return nil
}

// Thresholded is a Scorer with a threshold of its own, such as the Oracle,
// whose two answers depend on the share of noise.
type Thresholded interface {
	Threshold() float64
}

func (g *Gate) threshold() float64 {
	if g.Threshold > 0 {
		return g.Threshold
	}
	if t, ok := g.Scorer.(Thresholded); ok {
		return t.Threshold()
	}
	switch {
	case g.Policy == Hybrid:
		return 0.99
	}
	return 0.5
}

func (g *Gate) prior(d *feed.Detection) float64 {
	if g.Prior > 0 {
		return g.Prior
	}
	if p, ok := g.Scorer.(Priored); ok {
		if v := p.Prior(d); v > 0 && v < 1 {
			return v
		}
	}
	return 0.5
}

// Judge gives the verdict on one detection.
func (g *Gate) Judge(d *feed.Detection) Verdict {
	p := g.Scorer.Prob(d)
	v := Verdict{Prob: p, Keep: true}
	here := p
	if g.Here > 0 && g.Here < 1 {
		here = Rebase(p, g.prior(d), g.Here)
	}
	switch g.Policy {
	case Drop:
		v.Keep = here <= g.threshold()
	case Hybrid:
		v.Keep = here <= g.threshold()
		fallthrough
	case Soft:
		if v.Keep {
			most := g.Most
			if most <= 0 {
				most = 10
			}
			v.LLR = Ratio(p, g.prior(d), most)
		}
	}
	return v
}

// Ratio turns the probability p that a look is noise, from a calibrated scorer
// fitted where a share prior of all looks was noise, into the ratio of the
// likelihoods of what was seen (the chip: profile, strength and the rest) for a
// target and for noise, as a log, within most either way. By Bayes' rule
//
//	p / (1 - p) = P(chip | noise) / P(chip | target) · prior / (1 - prior)
//
// so that
//
//	P(chip | target) / P(chip | noise) = (1 - p) / p · prior / (1 - prior).
//
// The prior of the data the scorer learned from comes out again: what is left
// is what the chip says, whatever the share of noise where the tracker runs.
// That share the tracker knows by itself, in its density of false alarms.
func Ratio(p, prior, most float64) float64 {
	const tiny = 1e-12
	p = min(max(p, tiny), 1-tiny)
	l := math.Log((1-p)/p) + math.Log(prior/(1-prior))
	return min(max(l, -most), most)
}

// Rebase brings a probability p of noise, calibrated where a share prior was
// noise, to where a share here is: the same likelihood ratio, another prior.
func Rebase(p, prior, here float64) float64 {
	const tiny = 1e-12
	p = min(max(p, tiny), 1-tiny)
	odds := p / (1 - p) * here / (1 - here) * (1 - prior) / prior
	return odds / (1 + odds)
}

// Name says what the gate is, for results.
func (g *Gate) Name() string {
	if g == nil || g.Scorer == nil {
		return "none"
	}
	return fmt.Sprintf("%s %s %g", g.Scorer.Name(), g.Policy, g.threshold())
}
