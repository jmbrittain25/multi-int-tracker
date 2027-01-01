package fusion

import (
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// A library from physics alone: what an engineer would assume before seeing any
// data, from the published sizes of the classes and textbook values. It owes
// nothing to the simulator's model of reflections, so it is as wrong as a first
// library for real radar would be, and entities that report what they are teach
// it from there (Study).
//
//   - Strength: the radar cross section grows with the area of the silhouette
//     that the radar sees, the same for every class of a group: σ = k·A. k comes
//     from one textbook value for each group (Skolnik, Introduction to Radar
//     Systems, table 2.2, microwave): an automobile has 100 m², a cabin cruiser
//     10 m², a large jet airliner 40 m², on average over the sides.
//   - Spread: 8 dB around that mean, from any side. Real classes scatter less;
//     a wide spread says that the mean is a guess.
//   - Profile: the reflection lies evenly over a solid box of the class's size,
//     as the line of sight sees it, smeared by the resolution of the radar.

// Bandwidths are those that the radars use, roughly: one library each.
var Bandwidths = []float64{150e6, 300e6, 600e6}

// genericWorth is what a page from physics counts for, in looks, when the
// library is taught: little, since it is a guess.
const genericWorth = 4

const genericSD = 8 // dB

// fill says how much of each face of its box a class of a group presents to the
// radar: side, front and top. Aircraft are slender: a fuselage, thin wings.
var fill = map[wire.Kind][3]float64{
	wire.Ground:   {1, 1, 1},
	wire.Maritime: {1, 1, 1},
	wire.Air:      {0.5, 0.15, 0.3},
}

// anchor is one textbook value for each group: a class, and its mean RCS in m².
var anchor = map[wire.Kind]struct {
	class string
	rcs   float64
}{
	wire.Ground:   {"car", 100},
	wire.Maritime: {"fast_boat", 10},
	wire.Air:      {"airliner", 40},
}

// silhouette is the area that a box of a class shows from a side.
func silhouette(g wire.Kind, length, width, height, az, el float64) float64 {
	sa, ca := math.Sincos(az * math.Pi / 180)
	se, ce := math.Sincos(el * math.Pi / 180)
	f := fill[g]
	return f[0]*length*height*ce*math.Abs(sa) + f[1]*width*height*ce*math.Abs(ca) + f[2]*length*width*se
}

func group(c int) wire.Kind {
	if k := Classes[c].Kind; k != wire.Unknown {
		return k
	}
	return wire.Ground
}

// meanSilhouette is the mean over the sides, near the horizon.
func meanSilhouette(c int) float64 {
	k := &Classes[c]
	s := 0.0
	for a := range azBins {
		s += silhouette(group(c), k.Length, k.Width, k.Height, float64(a)*5, 7.5)
	}
	return s / azBins
}

// GenericLibraries makes the library from physics for the given bandwidths.
func GenericLibraries(bandwidths []float64) Libraries {
	gain := map[wire.Kind]float64{}
	for g, a := range anchor {
		gain[g] = a.rcs / meanSilhouette(classIdx[a.class])
	}
	var sets []*Library
	for _, bw := range bandwidths {
		s := &Library{Bandwidth: bw, Pages: make([][elBins][azBins]Page, len(Classes)-1)}
		for c := range s.Pages {
			k := &Classes[c]
			for e := range elBins {
				el := (float64(e) + 0.5) * 15
				for a := range azBins {
					az := float64(a) * 5
					p := &s.Pages[c][e][a]
					p.Mean = 10 * math.Log10(gain[group(c)]*silhouette(group(c), k.Length, k.Width, k.Height, az, el))
					p.SD = genericSD
					p.Shape = boxShape(k.Length, k.Width, k.Height, az, el, resolution(bw))
				}
			}
		}
		sets = append(sets, s)
	}
	return NewLibraries(sets, LibraryInfo{Origin: OriginGeneric, Worth: genericWorth,
		Note: fmt.Sprintf("physics only: RCS from silhouettes and textbook values, spread %d dB, profiles of solid boxes", genericSD)})
}

// resolution in range of a radar of this bandwidth, with a window that widens
// the peak by a fifth.
func resolution(bw float64) float64 { return 1.2 * 299792458 / (2 * bw) }

// boxShape is how the reflection of a solid box of even brightness spreads along
// the line of sight, on the places of a page.
func boxShape(length, width, height, az, el, res float64) (o [posBins]float32) {
	size := Projected(length, width, height, az, el)
	sa, ca := math.Sincos(az * math.Pi / 180)
	se, ce := math.Sincos(el * math.Pi / 180)
	// The box along the line is the sum of three even spreads.
	widths := [3]float64{length * math.Abs(ca) * ce, width * math.Abs(sa) * ce, height * math.Abs(se)}
	const fine = 4 // steps for each place of the page
	n := posBins * fine
	step := size * spread / float64(n) // metres
	d := make([]float64, n)
	d[n/2] = 1
	for _, w := range widths {
		k := int(math.Round(w / step))
		if k < 1 {
			continue
		}
		d = boxSmear(d, k)
	}
	sigma := res / 2.355 / step
	r := int(math.Ceil(3 * sigma))
	d = smear(d, func(i int) float64 { return math.Exp(-0.5 * float64(i*i) / (sigma * sigma)) }, r)
	total := 0.0
	var bins [posBins]float64
	for i, v := range d {
		bins[i/fine] += v
		total += v
	}
	for i := range bins {
		o[i] = float32((bins[i]/total + 1e-4) / (1 + 1e-4*posBins))
	}
	return
}

// boxSmear convolves d with an even spread over k steps.
func boxSmear(d []float64, k int) []float64 {
	cum := make([]float64, len(d)+1)
	for i, v := range d {
		cum[i+1] = cum[i] + v
	}
	at := func(i int) float64 { return cum[max(0, min(len(d), i))] }
	o := make([]float64, len(d))
	for i := range o {
		o[i] = (at(i+k/2+1) - at(i-(k-k/2)+1)) / float64(k)
	}
	return o
}

// smear convolves d with a kernel that is zero beyond reach on either side.
func smear(d []float64, kernel func(int) float64, reach int) []float64 {
	w := make([]float64, 2*reach+1)
	sum := 0.0
	for i := range w {
		w[i] = kernel(i - reach)
		sum += w[i]
	}
	o := make([]float64, len(d))
	for i, v := range d {
		if v == 0 {
			continue
		}
		for j, k := range w {
			if x := i + j - reach; x >= 0 && x < len(o) {
				o[x] += v * k / sum
			}
		}
	}
	return o
}
