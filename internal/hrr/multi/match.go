package multi

import (
	"math"
	"sort"
)

// Profiles of one entity from nearly the same geometry (same bandwidth, aspect
// within 5 degrees, 10 for ships, grazing within 4) keep some of its own
// shape; from other geometries they do not. So each set keeps its best looks as
// profiles, and two sets are compared only where their geometries match.

const (
	matchCells   = 48
	matchLooks   = 10   // kept for each set
	matchAspect  = 5.0  // degrees of folded aspect
	matchLong    = 10.0 // for targets longer than matchLongAt
	matchLongAt  = 40.0 // metres
	matchGrazing = 4.0
	matchEntry   = 4 + matchCells
)

// matchProfile is a look's power above noise around the middle of what is seen,
// on cells of 2^k bins.
func matchProfile(l *Look, t *Target) (k int, p []float64) {
	n := t.Last - t.First + 1
	for matchCells<<k < n*13/10 {
		k++
	}
	step := 1 << k
	mid := (t.First + t.Last) / 2
	from := mid - matchCells*step/2
	p = make([]float64, matchCells)
	for j := range p {
		for b := range step {
			if i := from + j*step + b; i >= 0 && i < len(t.Clean) {
				p[j] += t.Clean[i]
			}
		}
	}
	return k, p
}

// matchEntries are the best looks of a set for comparing by geometry, as
// entries of bandwidth bin, folded aspect, grazing, k and the cells.
func matchEntries(looks []Look, ts []Target, keep []float64) []float32 {
	var idx []int
	for i := range looks {
		if ts[i].OK && !math.IsNaN(looks[i].Aspect) && (keep == nil || keep[i] >= 0.5) {
			idx = append(idx, i)
		}
	}
	sort.Slice(idx, func(a, b int) bool { return ts[idx[a]].PeakSNR > ts[idx[b]].PeakSNR })
	var o []float32
	var kept []int
	for _, i := range idx {
		if len(kept) == matchLooks {
			break
		}
		// One look of each geometry is enough.
		dup := false
		for _, j := range kept {
			if bwBin(looks[i].Bandwidth) == bwBin(looks[j].Bandwidth) && math.Abs(looks[i].Folded()-looks[j].Folded()) < 1 && math.Abs(looks[i].Grazing-looks[j].Grazing) < 1 {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		kept = append(kept, i)
		k, p := matchProfile(&looks[i], &ts[i])
		o = append(o, float32(bwBin(looks[i].Bandwidth)), float32(looks[i].Folded()), float32(looks[i].Grazing), float32(k))
		for _, v := range p {
			o = append(o, float32(v))
		}
	}
	return o
}

// matchSame is the best likeness of the profiles of two sets in matching
// geometries, and how many pairs matched. long says the target is long.
func matchSame(a, b []float32, long bool) (best float64, n int) {
	tol := matchAspect
	if long {
		tol = matchLong
	}
	best = -1
	for i := 0; i+matchEntry <= len(a); i += matchEntry {
		for j := 0; j+matchEntry <= len(b); j += matchEntry {
			if a[i] != b[j] || math.Abs(float64(a[i+1]-b[j+1])) > tol || math.Abs(float64(a[i+2]-b[j+2])) > matchGrazing {
				continue
			}
			x, y := coarsen(a[i+4:i+matchEntry], int(a[i+3]), int(b[j+3])), coarsen(b[j+4:j+matchEntry], int(b[j+3]), int(a[i+3]))
			best = max(best, corrShift(x, y, 3))
			n++
		}
	}
	return best, n
}

// coarsen gives the amplitudes of cells of 2^k bins as cells of 2^to bins, if that is more.
func coarsen(p []float32, k, to int) []float64 {
	f := 1
	for k < to {
		f *= 2
		k++
	}
	o := make([]float64, matchCells)
	for j := range p {
		o[(j/f)+(matchCells-matchCells/f)/2] += float64(p[j])
	}
	for j := range o {
		o[j] = math.Sqrt(max(o[j], 0))
	}
	return o
}
