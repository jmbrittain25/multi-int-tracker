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
	// score gives, over the labelled pieces, the mean log probability of the true
	// class, the share where the likeliest class is right, and the mean
	// probability of the likeliest: well calibrated, the last two agree.
	classScore := func(s, t float64) (ll, top, sure float64) {
		for i := range truth {
			e := slices.Clone(rest[i])
			e.Add(lib[i], 1-s)
			e.Add(set[i], s*t)
			b := e.Beliefs(prior).Class
			ll += math.Log(max(b[truth[i]], 1e-4))
			k := 0
			for j := range b {
				if b[j] > b[k] {
					k = j
				}
			}
			sure += b[k]
			if k == truth[i] {
				top++
			}
		}
		n := float64(len(truth))
		return ll / n, top / n, sure / n
	}
	if len(truth) > 0 {
		best, at := math.Inf(-1), w.Class
		for _, s := range shares {
			ll, top, sure := classScore(s, 1)
			say("class share %.1f: mean log probability of the true class %.4f, right %.3f, said %.3f, over %d pieces", s, ll, top, sure, len(truth))
			if ll > best+1e-9 {
				best, at = ll, s
			}
		}
		w.Class = at
		for _, t := range []float64{0.5, 0.25} { // is the set too sure of itself?
			ll, top, sure := classScore(1, t)
			say("the set alone, its evidence times %.2f: mean log probability of the true class %.4f, right %.3f, said %.3f", t, ll, top, sure)
		}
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
		best := math.Inf(-1)
		for _, share := range shares {
			x := make([]float64, len(bad))
			for i := range bad {
				x[i] = (1-share)*odds(gate[i]) + share*odds(own[i])
			}
			scale, bias, ll := fitLogistic(x, bad)
			say("noise share %.1f: mean log probability of the truth %.5f, scale %.2f, bias %.2f, over %d hits in pieces, %d of them false alarms", share, ll, scale, bias, len(bad), k)
			if ll > best+1e-9 {
				best = ll
				w.Noise, w.NoiseScale, w.NoiseBias = share, math.Round(scale*100)/100, math.Round(bias*100)/100
			}
		}
		if w.NoiseScale == 1 {
			w.NoiseScale = 0 // stands for 1
		}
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

// fitLogistic fits p = 1/(1+exp(-(a x + b))) to the truth by Newton's method,
// with steps halved until they help, and gives a, b and the mean log
// probability of the truth.
func fitLogistic(x []float64, y []bool) (a, b, ll float64) {
	score := func(a, b float64) float64 {
		s := 0.0
		for i := range x {
			p := 1 / (1 + math.Exp(-(a*x[i] + b)))
			if !y[i] {
				p = 1 - p
			}
			s += math.Log(max(p, 1e-6))
		}
		return s / float64(max(1, len(x)))
	}
	a = 1
	ll = score(a, b)
	for range 50 {
		var g [2]float64
		var h [2][2]float64
		for i := range x {
			p := 1 / (1 + math.Exp(-(a*x[i] + b)))
			t := 0.0
			if y[i] {
				t = 1
			}
			w := p * (1 - p)
			g[0] += (t - p) * x[i]
			g[1] += t - p
			h[0][0] += w * x[i] * x[i]
			h[0][1] += w * x[i]
			h[1][1] += w
		}
		n := float64(len(x))
		h[0][0] += 1e-3 * n // a little, so that it can always be solved
		h[1][1] += 1e-3 * n
		det := h[0][0]*h[1][1] - h[0][1]*h[0][1]
		da := (h[1][1]*g[0] - h[0][1]*g[1]) / det
		db := (h[0][0]*g[1] - h[0][1]*g[0]) / det
		moved := false
		for range 30 {
			na, nb := clamp(a+da, 0.02, 5), clamp(b+db, -15, 15)
			if v := score(na, nb); v > ll {
				a, b, ll, moved = na, nb, v, true
				break
			}
			da, db = da/2, db/2
		}
		if !moved || math.Abs(da)+math.Abs(db) < 1e-6 {
			break
		}
	}
	return a, b, ll
}
