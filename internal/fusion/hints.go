package fusion

import (
	"encoding/binary"
	"math"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Hints are a way back from the fusion to a tracker without a call for each
// detection: after every round the fusion tells the tracker, for each of its
// tracks, what the thing is taken for, with everything that is known of it by
// then (late reports, images, earlier passes). The tracker compares detections
// with that, by the library, until the next round. A track that began since the
// last round has no hint.

// Hint is what the fusion says of one track: classes and length.
type Hint struct {
	Classes []feed.Guess
	Length  float64
	Sigma   float64
}

// hintLeast is the least probability of a class that a hint names.
const hintLeast = 0.01

// Hints gives those of the tracks named, as the fusion sees them now. Tracks
// that it has not given to an entity yet are left out.
func (e *Engine) Hints(tracks []string) map[string]Hint {
	o := map[string]Hint{}
	for _, t := range tracks {
		n := e.lastOf[t]
		if n == nil || n.ent == nil {
			continue
		}
		b := e.Graph.Beliefs(n.ent)
		h := Hint{Length: round(b.Length, 1), Sigma: round(b.Sigma, 1)}
		for _, g := range b.Guesses() {
			if g.Prob >= hintLeast {
				h.Classes = append(h.Classes, feed.Guess{Name: g.Name, Prob: round(g.Prob, 3)})
			}
		}
		o[t] = h
	}
	return o
}

// Bytes is the size of a hint on the wire: a track ID of 8 bytes, a byte for
// each class and one for its probability, and two numbers of two bytes.
func (h Hint) Bytes() int { return 8 + 2*len(h.Classes) + 4 }

// MarshalBinary writes a hint as Bytes says, but for the track ID.
func (h Hint) MarshalBinary() ([]byte, error) {
	b := []byte{byte(len(h.Classes))}
	for _, g := range h.Classes {
		b = append(b, byte(classIdx[g.Name]), byte(math.Round(g.Prob*255)))
	}
	b = binary.LittleEndian.AppendUint16(b, uint16(min(h.Length*10, math.MaxUint16)))
	return binary.LittleEndian.AppendUint16(b, uint16(min(h.Sigma*10, math.MaxUint16))), nil
}

// evidence is a hint as evidence: what the fusion believes, without its prior.
func (h Hint) evidence() Evidence {
	e := GuessEvidence(h.Classes, 0.02)
	cp := classLogPrior()
	for i := range e {
		e[i] -= cp[Cells[i].Class]
	}
	e.Add(SizeEvidence(h.Length, h.Sigma+0.05*h.Length+0.5, 0.05), 1)
	return e
}

// classLogPrior is the log of the share of each class before any evidence.
var classLogPrior = sync.OnceValue(func() []float64 {
	o := make([]float64, len(Classes))
	for c := range o {
		o[c] = logSum(logPrior[c*len(scales):(c+1)*len(scales)], make(Evidence, len(scales)))
	}
	return o
})

// HintScorer scores detections against the hints that the fusion sent last. It
// runs in the tracker's process, with the library file and nothing else.
type HintScorer struct {
	Libs  Libraries
	Tune  Tune
	prior Evidence
	// Weight of a comparison and its limits, as for Engine.Score.
	Weight, Least, Most float64
	mu                  sync.Mutex
	hints               map[string]Evidence
	totals              map[string]float64
}

// NewHintScorer has the weights of the scores from the fusion.
func NewHintScorer(l *Learned, libs Libraries) *HintScorer {
	return &HintScorer{Libs: libs, Tune: l.Tune, prior: l.Prior(), Weight: l.Feature, Least: mostAgainst, Most: mostFor}
}

// Library is the ID of the library that it compares by.
func (s *HintScorer) Library() string { return s.Libs.ID() }

// Take puts in the hints of a round, in place of those before.
func (s *HintScorer) Take(h map[string]Hint) {
	ev, tot := make(map[string]Evidence, len(h)), make(map[string]float64, len(h))
	for t, x := range h {
		e := x.evidence()
		ev[t], tot[t] = e, logSum(e, s.prior)
	}
	s.mu.Lock()
	s.hints, s.totals = ev, tot
	s.mu.Unlock()
}

// Score is a feedtracker.Tracker.Scorer.
func (s *HintScorer) Score(track string, d *feed.Detection, course, sigma float64) float64 {
	s.mu.Lock()
	h, total := s.hints[track], s.totals[track]
	s.mu.Unlock()
	if h == nil {
		return 0
	}
	l := Prepare(d, course, math.Min(sigma, 2))
	z := s.Libs.For(d.HRR.Bandwidth).Evidence(&l, s.Tune.HRRTrust)
	v := logSum(sum(h, z), s.prior) - total - logSum(z, s.prior)
	return clamp(s.Weight*v, s.Least, s.Most)
}
