package lab

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// Injected says what Inject added.
type Injected struct {
	Ratio float64 // asked for: noise detections for each true one
	Seed  uint64
	Added int
	// True and Noise count the detections before and after.
	True         int
	Noise, After int
	// ByMode counts what was added in each search mode.
	ByMode map[string]int
}

// InjectNote is the truth note of an injected detection.
const InjectNote = "injected"

// Inject gives a copy of the recording with more noise: as many copies of its
// own false detections as make ratio noise detections for each true one,
// counting the noise that it has already. It stands in for a simulator that
// makes more noise itself, and serves for ratios that the simulator did not
// run.
//
// Each copy takes the time, sensor, dwell, platform and covariance of a real
// detection (the anchor, drawn at random from all detections, so that noise
// goes where looks go), and the profile, strength and RCS of a real false
// detection of the same search mode. It lies at a random place within the
// footprint of the anchor's dwell, as far as the recording shows it: the box
// around all detections of the dwell, widened by a quarter of its size and by
// at least 10 km on each side. Its speed towards the radar is random within
// what the mode detects, as seen in the recording. Range, grazing angle and the
// bearing to the radar follow from the place. The same seed gives the same
// copies.
func (r *Recording) Inject(ratio float64, seed uint64) (*Recording, Injected) {
	in := Injected{Ratio: ratio, Seed: seed, ByMode: map[string]int{}}
	type box struct {
		lon, lat             float64 // origin
		east0, east1, n0, n1 float64
		count                int
	}
	dwells := map[string]*box{}
	var all []int
	noise := map[string][]*feed.Detection{}
	var anyNoise []*feed.Detection
	speed := map[string][2]float64{}
	for i := range r.Items {
		d := r.Items[i].Detection
		if d == nil {
			continue
		}
		all = append(all, i)
		if len(r.Items[i].Entities) > 0 {
			in.True++
		} else {
			in.Noise++
			noise[d.Mode] = append(noise[d.Mode], d)
			anyNoise = append(anyNoise, d)
		}
		v := math.Abs(d.RangeRate)
		if s, ok := speed[d.Mode]; ok {
			speed[d.Mode] = [2]float64{min(s[0], v), max(s[1], v)}
		} else {
			speed[d.Mode] = [2]float64{v, v}
		}
		k := d.Dwell + "|" + d.Mode
		b := dwells[k]
		if b == nil {
			b = &box{lon: d.Position.Lon, lat: d.Position.Lat}
			dwells[k] = b
		}
		e, n := geo.Offset(b.lon, b.lat, d.Position.Lon, d.Position.Lat)
		b.east0, b.east1, b.n0, b.n1 = min(b.east0, e), max(b.east1, e), min(b.n0, n), max(b.n1, n)
		b.count++
	}
	want := int(math.Round(ratio*float64(in.True))) - in.Noise
	if want <= 0 || len(anyNoise) == 0 {
		in.After = in.Noise
		return r, in
	}
	rnd := rand.New(rand.NewPCG(seed, 0x6e6f697365)) // "noise"
	o := *r
	o.Items = make([]Item, 0, len(r.Items)+want)
	o.Items = append(o.Items, r.Items...)
	for k := range want {
		a := r.Items[all[rnd.IntN(len(all))]].Detection
		from := noise[a.Mode]
		if len(from) == 0 {
			from = anyNoise
		}
		t := from[rnd.IntN(len(from))]
		b := dwells[a.Dwell+"|"+a.Mode]
		widen := func(lo, hi float64) (float64, float64) {
			w := max(0.25*(hi-lo), 10e3)
			return lo - w, hi + w
		}
		e0, e1 := widen(b.east0, b.east1)
		n0, n1 := widen(b.n0, b.n1)
		lon, lat := geo.Step(b.lon, b.lat, e0+rnd.Float64()*(e1-e0), n0+rnd.Float64()*(n1-n0))
		alt := a.Position.Alt
		if a.Mode == "air" {
			alt = t.Position.Alt
		}
		d := *t
		d.Header = a.Header
		d.ID = fmt.Sprintf("mti-j%07d", k)
		d.Mode, d.Dwell, d.Platform = a.Mode, a.Dwell, a.Platform
		d.Position = feed.Position{Lon: lon, Lat: lat, Alt: alt, Cov: a.Position.Cov}
		d.RangeSigma, d.CrossSigma, d.RateSigma = a.RangeSigma, a.CrossSigma, a.RateSigma
		s := speed[a.Mode]
		d.RangeRate = s[0] + rnd.Float64()*(s[1]-s[0])
		if rnd.IntN(2) == 0 {
			d.RangeRate = -d.RangeRate
		}
		p := geo.ToECEF(lon, lat, alt)
		los := a.Platform.Pos.Sub(p)
		d.Range = los.Norm()
		enu := geo.ENU(lon, lat)
		u := los.Scale(1 / d.Range).Mul(&enu)
		d.Grazing = math.Asin(max(-1, min(1, u[2]))) / geo.Deg
		d.LookBearing = math.Mod(math.Atan2(u[0], u[1])/geo.Deg+360, 360)
		o.Items = append(o.Items, Item{Detection: &d, Note: InjectNote})
		in.ByMode[a.Mode]++
	}
	in.Added = want
	in.After = in.Noise + want
	slices.SortStableFunc(o.Items, func(a, b Item) int {
		x, y := a.Header(), b.Header()
		return cmp.Or(x.Available.Compare(y.Available), strings.Compare(x.ID, y.ID))
	})
	return &o, in
}
