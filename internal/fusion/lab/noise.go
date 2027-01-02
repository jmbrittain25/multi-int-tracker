package lab

import (
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Flagging says how well false alarms are flagged: a detection is flagged when
// its probability of a false alarm is above one half.
type Flagging struct {
	Noise, Real     int // detections of nothing, and of something
	Flagged, Caught int // flagged, and of those false alarms
	Precision       float64
	Recall          float64
	AUC             float64 // that a false alarm is judged likelier one than a true detection
}

// Noise scores the flags on false alarms at the end of a replay: of the gate
// alone, and as the fusion last judged them, with the looks of their piece
// read together where they are in one. Also for the detections in pieces only,
// where reading looks together can change anything.
func Noise(r *Recording, e *fusion.Engine) map[string]Flagging {
	hits := map[string]*fusion.Hit{}
	for x := range e.Graph.Entities {
		for _, n := range x.Nodes {
			if n.Piece != nil {
				for _, h := range n.Piece.Hits {
					hits[h.ID] = h
				}
			}
		}
	}
	var p [4][2][]float64 // gate, fused, gate in pieces, fused in pieces; of noise, of the real
	for i := range r.Items {
		d := r.Items[i].Detection
		if d == nil {
			continue
		}
		k := 1
		if len(r.Items[i].Entities) == 0 {
			k = 0
		}
		h := hits[d.ID]
		if h == nil {
			g := e.Learned.Judge(d).FalseProb
			p[0][k] = append(p[0][k], g)
			p[1][k] = append(p[1][k], g)
			continue
		}
		g, f := h.GateProb(), h.FalseProb()
		p[0][k] = append(p[0][k], g)
		p[1][k] = append(p[1][k], f)
		p[2][k] = append(p[2][k], g)
		p[3][k] = append(p[3][k], f)
	}
	o := map[string]Flagging{}
	for i, name := range []string{"gate", "fused", "gate, in pieces", "fused, in pieces"} {
		o[name] = flagging(p[i][0], p[i][1])
	}
	return o
}

func flagging(bad, good []float64) Flagging {
	s := Flagging{Noise: len(bad), Real: len(good)}
	for _, x := range bad {
		if x > 0.5 {
			s.Flagged++
			s.Caught++
		}
	}
	for _, x := range good {
		if x > 0.5 {
			s.Flagged++
		}
	}
	s.Precision = float64(s.Caught) / float64(max(1, s.Flagged))
	s.Recall = float64(s.Caught) / float64(max(1, s.Noise))
	g := slices.Sorted(slices.Values(good))
	for _, x := range bad {
		lo, _ := slices.BinarySearch(g, x)
		hi := lo
		for hi < len(g) && g[hi] == x {
			hi++
		}
		s.AUC += (float64(lo) + 0.5*float64(hi-lo)) / float64(max(1, len(g)))
	}
	s.AUC /= float64(max(1, len(bad)))
	return s
}
