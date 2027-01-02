package hotstate

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Harsh makes the RCS of detections worse than the simulator makes it, for the
// study only. The simulator's RCS is a band average over the whole profile,
// and with 150 to 600 MHz of bandwidth that average is much steadier than what
// published measurements of ships and vehicles show from look to look. Harsh
// adds three things on top, in dB, to d.RCS and to the profile, so that RCS and
// HRR stay consistent with each other (the first two scale the target's echo
// above noise, the last the whole profile with its noise level):
//
//   - for each entity, a random smooth function of the side it is seen from and
//     of the grazing angle (flashes and nulls that the simulator's parts do not
//     make), with a correlation of a few degrees;
//   - for each satellite, a calibration offset that stays for the whole run;
//   - for each look, a fluctuation like that of a Swerling target: the power is
//     drawn from a gamma distribution of mean 1.
//
// Everything is drawn from the seed and the names of entity, satellite and
// detection, so that a run can be repeated. The radar does not know of any of
// it: RCSSigma is left as it is.
type Harsh struct {
	Name string
	Seed uint64
	// Aspect is one sigma of the smooth function of aspect, in dB, and
	// AspectCorr its correlation length in degrees of aspect.
	Aspect, AspectCorr float64
	// GrazingCorr is the correlation length of the same function in degrees of
	// grazing angle.
	GrazingCorr float64
	// Satellite is one sigma of the calibration offset of each satellite, dB.
	Satellite float64
	// Looks is the number of degrees of freedom of the fluctuation of one look
	// (2 is Swerling 1 and 2, 4 is Swerling 3 and 4); 0 means none.
	Looks float64
}

// Harshness is a setting of Harsh by name: none (or normal), mild or harsh. A setting can
// also be written out as aspect=3,corr=3,grazing=5,sat=1.5,dof=4,seed=1.
func Harshness(s string) (*Harsh, error) {
	switch s {
	case "", "none", "normal":
		return nil, nil
	case "mild":
		return &Harsh{Name: s, Seed: 1, Aspect: 2, AspectCorr: 5, GrazingCorr: 8, Satellite: 1, Looks: 8}, nil
	case "harsh":
		return &Harsh{Name: s, Seed: 1, Aspect: 4, AspectCorr: 3, GrazingCorr: 5, Satellite: 2, Looks: 4}, nil
	}
	h := &Harsh{Name: s, Seed: 1, AspectCorr: 3, GrazingCorr: 5}
	for _, kv := range strings.Split(s, ",") {
		k, v, ok := strings.Cut(kv, "=")
		x, err := strconv.ParseFloat(v, 64)
		if !ok || err != nil {
			return nil, fmt.Errorf("harsh RCS %q: want none, mild, harsh or key=value,... (%s)", s, kv)
		}
		switch k {
		case "aspect":
			h.Aspect = x
		case "corr":
			h.AspectCorr = x
		case "grazing":
			h.GrazingCorr = x
		case "sat":
			h.Satellite = x
		case "dof":
			h.Looks = x
		case "seed":
			h.Seed = uint64(x)
		default:
			return nil, fmt.Errorf("harsh RCS: no setting %q", k)
		}
	}
	return h, nil
}

// terms of the random function of each entity: enough for it to look like a
// Gaussian process.
const terms = 24

// wave is one term: cos(k·az + w·el + phase).
type wave struct{ k, w, phase float64 }

func (h *Harsh) waves(entity string) []wave {
	r := rand.New(rand.NewPCG(h.Seed, hash(entity)))
	o := make([]wave, terms)
	// Whole turns around the circle, so that the function is the same at 0 and
	// 360 degrees; their spread gives the correlation length.
	spread := 360 / (2 * math.Pi * max(h.AspectCorr, 0.1))
	for i := range o {
		o[i] = wave{math.Round(r.NormFloat64()*spread) * 2 * math.Pi / 360, r.NormFloat64() / max(h.GrazingCorr, 0.1), 2 * math.Pi * r.Float64()}
	}
	return o
}

// Offset is what Harsh adds, in dB, to a look of an entity (empty for a false
// detection) at a side seen of az degrees (0 to 360, from the bow to the right)
// and the grazing angle el, from the satellite sat, for the detection id.
func (h *Harsh) Offset(entity string, az, el float64, sat, id string) float64 {
	t, c := h.offset(h.waves(entity), entity, az, el, sat, id)
	return t + c
}

func (h *Harsh) offset(ws []wave, entity string, az, el float64, sat, id string) (target, calibration float64) {
	if entity != "" && h.Aspect > 0 {
		s := 0.0
		for _, w := range ws {
			s += math.Cos(w.k*az + w.w*el + w.phase)
		}
		target += h.Aspect * math.Sqrt(2.0/terms) * s
	}
	if h.Looks > 0 {
		r := rand.New(rand.NewPCG(h.Seed^0x100c5, hash(id)))
		target += 10 * math.Log10(gamma(r, h.Looks/2)/(h.Looks/2))
	}
	if h.Satellite > 0 {
		calibration = h.Satellite * rand.New(rand.NewPCG(h.Seed^0x5a7e11, hash(sat))).NormFloat64()
	}
	return target, calibration
}

// Apply changes a detection by what Offset gives, and returns that.
func (h *Harsh) Apply(d *feed.Detection, entity string, az, el float64) float64 {
	t, c := h.offset(h.waves(entity), entity, az, el, d.Sensor, d.ID)
	return apply(d, t, c)
}

// apply scales the echo of the target above the mean noise of a bin by target
// dB, as a flash or a fade of the target does not change the receiver's noise,
// and then the whole profile and its noise level by the calibration of the
// satellite, which does. RCS moves by both, SNR by the first.
func apply(d *feed.Detection, target, calibration float64) float64 {
	d.RCS += target + calibration
	d.SNR += target
	noise := math.Pow(10, d.HRR.Noise/10)
	g := math.Pow(10, target/10)
	for i, v := range d.HRR.Profile {
		p := math.Pow(10, float64(v)/10)
		if p > noise {
			p = noise + (p-noise)*g
		}
		d.HRR.Profile[i] = float32(10*math.Log10(p) + calibration)
	}
	d.HRR.Noise += calibration
	return target + calibration
}

// Applier keeps the functions of entities, for many detections.
type Applier struct {
	h  *Harsh
	ws map[string][]wave
}

func (h *Harsh) Applier() *Applier { return &Applier{h, map[string][]wave{}} }

func (a *Applier) Apply(d *feed.Detection, entity string, az, el float64) float64 {
	ws, ok := a.ws[entity]
	if !ok && entity != "" {
		ws = a.h.waves(entity)
		a.ws[entity] = ws
	}
	t, c := a.h.offset(ws, entity, az, el, d.Sensor, d.ID)
	return apply(d, t, c)
}

// gamma draws from a gamma distribution of the given shape and scale 1
// (Marsaglia and Tsang).
func gamma(r *rand.Rand, shape float64) float64 {
	if shape < 1 {
		return gamma(r, shape+1) * math.Pow(r.Float64(), 1/shape)
	}
	d := shape - 1.0/3
	c := 1 / math.Sqrt(9*d)
	for {
		x := r.NormFloat64()
		v := 1 + c*x
		if v <= 0 {
			continue
		}
		v = v * v * v
		u := r.Float64()
		if u < 1-0.0331*x*x*x*x || math.Log(u) < 0.5*x*x+d*(1-v+math.Log(v)) {
			return d * v
		}
	}
}

// hash is FNV-1a with a final mix, for names.
func hash(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	h ^= h >> 31
	h *= 0xbf58476d1ce4e5b9
	return h ^ h>>29
}
