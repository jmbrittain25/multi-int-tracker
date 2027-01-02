package multi

import (
	"encoding/json"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
)

// RCS changes a great deal with aspect: one ship can be 15 dB apart from two
// satellites minutes apart. So RCS is kept by geometry (folded aspect in steps of
// 10 degrees, grazing and bandwidth) and two sets are compared only where their
// geometries are the same.

const (
	foldBins = 18
	grazBins = 4
	bwBins   = 3
	geoBins  = foldBins * grazBins * bwBins
)

func grazBin(g float64) int {
	switch {
	case g < 10:
		return 0
	case g < 20:
		return 1
	case g < 35:
		return 2
	}
	return 3
}

func bwBin(b float64) int {
	switch {
	case b < 220e6:
		return 0
	case b < 450e6:
		return 1
	}
	return 2
}

// geoBin is the geometry of a look, or -1 if its aspect is not known.
func geoBin(l *Look) int {
	if math.IsNaN(l.Aspect) {
		return -1
	}
	f := min(foldBins-1, int(l.Folded()/10))
	return (f*grazBins+grazBin(l.Grazing))*bwBins + bwBin(l.Bandwidth)
}

// classBin is the geometry without bandwidth, for the RCS of classes.
func classBin(l *Look) int {
	if math.IsNaN(l.Aspect) {
		return -1
	}
	f := min(foldBins-1, int(l.Folded()/10))
	return f*grazBins + grazBin(l.Grazing)
}

// rcsTable is what RCS says, fit on seed 3 by scripts/multilook/fit_rcs.py.
type rcsTable struct {
	// SameSD is the spread in dB of the difference of RCS between two looks at one
	// entity in the same geometry, on different passes. OtherSD is that between
	// looks at two entities of the same class.
	SameSD, OtherSD float64
	// Trust weighs the RCS of each look in ClassLL: looks of one set are not
	// independent, and the table is coarse.
	Trust float64
	// Classes holds, for each class in the order of class.All and each geometry
	// without bandwidth, the mean and sd of RCS in dBsm and the looks behind it.
	// The last entry of each class is over all geometries.
	Classes [][][3]float64
	Fit     string
}

var rcsModel = rcsTable{SameSD: 4, OtherSD: 6, Trust: 0.3}

func init() {
	var t rcsTable
	if err := json.Unmarshal(calibRCS, &t); err != nil {
		panic("multi: calib/rcs.json: " + err.Error())
	}
	if t.SameSD > 0 {
		rcsModel = t
	}
}

// rcsClassLL is the log likelihood of the RCS of the looks for each class, each
// look in its own geometry. Nil without a table.
func rcsClassLL(looks []Look, ts []Target) []float64 {
	if len(rcsModel.Classes) != len(class.All) {
		return nil
	}
	o := make([]float64, len(class.All))
	for i := range looks {
		k := classBin(&looks[i])
		if k < 0 || (ts != nil && !ts[i].OK) {
			continue
		}
		for c := range o {
			cells := rcsModel.Classes[c]
			cell := cells[len(cells)-1]
			if k < len(cells)-1 && cells[k][2] >= 8 {
				cell = cells[k]
			}
			if cell[2] == 0 {
				continue
			}
			sd := math.Hypot(math.Hypot(cell[1], looks[i].RCSSigma), 1)
			z := (looks[i].RCS - cell[0]) / sd
			o[c] += rcsModel.Trust * math.Log(0.97*math.Exp(-z*z/2)/sd+0.03/40)
		}
	}
	return o
}

// geoRCS is the mean RCS of a set in each geometry it was seen in: as triples of
// bin, mean dBsm and looks, for an embedding.
func geoRCS(looks []Look, ts []Target) []float32 {
	var sum, n [geoBins]float64
	for i := range looks {
		k := geoBin(&looks[i])
		if k < 0 || (ts != nil && !ts[i].OK) {
			continue
		}
		sum[k] += looks[i].RCS
		n[k]++
	}
	var o []float32
	for k := range n {
		if n[k] > 0 {
			o = append(o, float32(k), float32(sum[k]/n[k]), float32(n[k]))
		}
	}
	return o
}

// rcsSame is the log likelihood ratio, one entity against two of one class, from
// the geometries two sets share, and how many they share.
func rcsSame(a, b []float32) (llr float64, shared int) {
	at := map[int][2]float64{}
	for i := 0; i+2 < len(a); i += 3 {
		at[int(a[i])] = [2]float64{float64(a[i+1]), float64(a[i+2])}
	}
	vs, vo := sq(rcsModel.SameSD), sq(rcsModel.OtherSD)
	for i := 0; i+2 < len(b); i += 3 {
		x, ok := at[int(b[i])]
		if !ok {
			continue
		}
		d := x[0] - float64(b[i+1])
		v := 0.5*math.Log(vo/vs) - d*d/2*(1/vs-1/vo)
		llr += clamp(v, -3, 3)
		shared++
	}
	return llr, shared
}
