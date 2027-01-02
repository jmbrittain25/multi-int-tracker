package fusion

import (
	"math"
	"slices"
)

// FitMulti fits the weights of a reader of many looks on labelled runs whose
// pieces were read with it (Config.MultiLook), all else as l has it. isNoise
// says which detections were false alarms. Each weight is fitted on its own:
//
//   - Class: the share that gives the true class of labelled pieces the best
//     mean log probability.
//   - Same: the weight that best picks the true predecessor of each labelled
//     node among those the graph offers, with the learned weights of the rest,
//     as Learn does for them.
//   - Noise: the share that gives the truth of the hits in pieces the best mean
//     log probability.
func FitMulti(l *Learned, name string, runs [][]Labelled, isNoise func(id string) bool, say func(string, ...any)) (MultiWeights, error) {
	ml, err := newMultiLook(name, l)
	if err != nil {
		return MultiWeights{}, err
	}
	w := ml.W
	prior := l.Prior()
	shares := []float64{0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1}

	// Class and size.
	var rest, lib, set []Evidence
	var truth []int
	for _, run := range runs {
		for _, n := range run {
			p := n.Piece
			if p == nil || n.Class == "" || p.set == nil || p.set.ev == nil || p.lib == nil {
				continue
			}
			r := slices.Clone(p.Ev)
			r.Add(p.Looks, -1)
			rest, lib, set = append(rest, r), append(lib, p.lib), append(set, p.set.ev)
			truth = append(truth, classIdx[n.Class])
		}
	}
	if len(truth) > 0 {
		best, at := math.Inf(-1), w.Class
		for _, s := range shares {
			sum := 0.0
			for i := range truth {
				e := slices.Clone(rest[i])
				e.Add(lib[i], 1-s)
				e.Add(set[i], s)
				sum += math.Log(max(e.Beliefs(prior).Class[truth[i]], 1e-4))
			}
			sum /= float64(len(truth))
			say("class share %.1f: mean log probability of the true class %.4f over %d pieces", s, sum, len(truth))
			if sum > best+1e-9 {
				best, at = sum, s
			}
		}
		w.Class = at
	}

	// Noise.
	var gate, own []float64
	var bad []bool
	for _, run := range runs {
		for _, n := range run {
			if n.Piece == nil {
				continue
			}
			for _, h := range n.Piece.Hits {
				if h.judged {
					gate, own, bad = append(gate, h.bogus), append(own, h.setNoise), append(bad, isNoise(h.ID))
				}
			}
		}
	}
	if len(bad) > 0 {
		k := 0
		for _, b := range bad {
			if b {
				k++
			}
		}
		best, at := math.Inf(-1), w.Noise
		for _, s := range shares {
			sum := 0.0
			for i := range bad {
				q := mixOdds(gate[i], own[i], s)
				if !bad[i] {
					q = 1 - q
				}
				sum += math.Log(max(q, 1e-6))
			}
			sum /= float64(len(bad))
			say("noise share %.1f: mean log probability of the truth %.5f over %d hits in pieces, %d of them false alarms", s, sum, len(bad), k)
			if sum > best+1e-12 {
				best, at = sum, s
			}
		}
		w.Noise = at
	}

	// Joins.
	type choice struct {
		base, set []float64 // the first is "none"
		right     int
	}
	var cs []choice
	off := &multiLook{Name: ml.Name, X: ml.X, W: ml.W}
	off.W.Same = 0 // that the pruning of predecessors does not depend on it
	for _, run := range runs {
		g := NewGraph(l, Uses{Features: true})
		g.ml = off
		begin := math.Inf(1)
		for _, n := range run {
			begin = min(begin, n.A.T)
		}
		var ns []*Node
		truth := map[*Node]string{}
		copyOf := map[*Node]*Node{}
		for _, n := range run {
			if n.A.T > begin+window {
				continue
			}
			m := *n.Node // a fresh copy: other graphs hold the original
			m.preds, m.succs, m.ent, m.same = nil, nil, nil, nil
			ns = append(ns, &m)
			truth[&m] = n.Entity
			copyOf[n.Node] = &m
		}
		for _, m := range ns {
			m.hint = copyOf[m.hint]
			g.Add(m)
		}
		g.Connect(ns)
		// The true predecessor is the last node of the same entity before it.
		last := map[string]*Node{}
		order := slices.Clone(ns)
		slices.SortStableFunc(order, func(a, b *Node) int { return compareFloat(a.A.T, b.A.T) })
		before := map[*Node]*Node{}
		for _, m := range order {
			if e := truth[m]; e != "" {
				before[m] = last[e]
				last[e] = m
			}
		}
		for _, m := range ns {
			if truth[m] == "" || len(m.preds) == 0 || m.A.T < g.first+3600 || m.looks() == nil {
				continue
			}
			c := choice{base: []float64{0}, set: []float64{0}}
			for i, p := range m.preds {
				v := p.kin + p.from.bias + l.Feature*Same(p.from.Ev, m.Ev, g.prior) // as the sampler weighs it
				c.base = append(c.base, v)
				c.set = append(c.set, g.setSame(p.from, m))
				if p.from == before[m] {
					c.right = i + 1
				}
			}
			cs = append(cs, c)
		}
	}
	score := func(k float64) float64 {
		s := 0.0
		for _, c := range cs {
			t, r := math.Inf(-1), 0.0
			for i := range c.base {
				v := c.base[i] + k*c.set[i]
				if i == 0 {
					v = 0
				}
				if i == c.right {
					r = v
				}
				t = addLog(t, v)
			}
			s += r - t
		}
		return s / float64(max(1, len(cs)))
	}
	if len(cs) > 0 {
		best, at := score(0), 0.0
		for k := 0.1; k <= 3.0001; k += 0.1 {
			if s := score(k); s > best+1e-6 {
				best, at = s, k
			}
		}
		say("joins: log score %.4f without the set, %.4f with weight %.1f, over %d choices", score(0), best, at, len(cs))
		w.Same = math.Round(at*10) / 10
	}
	return w, nil
}

func compareFloat(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}
