package lab

import (
	"bufio"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// HRRDump is what DumpHRR wrote.
type HRRDump struct {
	N, Noise int
	Modes    map[string]int
	Kinds    map[string]int // of noise
}

// DumpHRR writes every MTI detection with a profile of a recording to a folder,
// for training and judging models of single looks in Python:
//
//   - chips.npy: float32 [N, hrr.ChipBins], hrr.Chip
//   - side.npy: float32 [N, len(hrr.SideNames)], hrr.Side
//   - feats.npy: float32 [N, F], the classical features that need no aspect
//     (hrr.Extract without Length), named in feats.json
//   - scores.npy: float32 [N, 2]: hrr.NoiseRules and hrr.NoiseProb
//   - length_true_aspect.npy: float32 [N, 4]: hrr's length and its sigma at the
//     true aspect, then at an aspect 10 degrees off at random (one sigma) with
//     AspectSD 10, as a track's course might be; NaN where the aspect is not
//     known. For judging only, as a tracker knows the aspect only from its track
//   - meta.csv: the header of each detection and the truth beside it.
//
// The features see the detection's own grazing and the true aspect; the aspect
// is unknown (NaN) for noise and for entities that stand still.
func DumpHRR(path string, part time.Duration, dir string) (*HRRDump, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	meta, err := os.Create(filepath.Join(dir, "meta.csv"))
	if err != nil {
		return nil, err
	}
	defer meta.Close()
	mw := bufio.NewWriterSize(meta, 1<<20)
	w := csv.NewWriter(mw)
	w.Write(MetaColumns)
	keep := featureColumns()
	var chips, side, feats, scores, lengths []float32
	o := &HRRDump{Modes: map[string]int{}, Kinds: map[string]int{}}
	rnd := rand.New(rand.NewPCG(7, 10))
	f := func(x float64) string {
		if math.IsNaN(x) {
			return ""
		}
		return strconv.FormatFloat(x, 'f', -1, 64)
	}
	unix := func(t time.Time) string { return strconv.FormatFloat(float64(t.UnixMilli())/1000, 'f', 3, 64) }
	err = Stream(path, part, func(r *Recording, it *Item) error {
		d := it.Detection
		if d == nil || len(d.HRR.Profile) == 0 {
			return nil
		}
		t := Truth(r, it)
		l := hrr.Prepare(d, t.Aspect, d.Grazing)
		x := hrr.Extract(&l)
		v := x.Vector()
		chips = append(chips, hrr.Chip(&l)...)
		side = append(side, hrr.Side(&l)...)
		for _, k := range keep {
			feats = append(feats, v[k])
		}
		scores = append(scores, float32(hrr.NoiseRules(&l)), float32(hrr.NoiseProb(&l)))
		off := l
		off.Aspect, off.AspectSD = fold(t.Aspect+10*rnd.NormFloat64()), 10
		y := hrr.Extract(&off)
		lengths = append(lengths, float32(x.Length), float32(math.Sqrt(x.LengthVar)), float32(y.Length), float32(math.Sqrt(y.LengthVar)))
		noise := 0
		if len(it.Entities) == 0 {
			noise = 1
			o.Noise++
		}
		o.N++
		o.Modes[d.Mode]++
		kind, _, _ := strings.Cut(it.Note, " ") // fixed places add " spot:..."
		if noise == 1 {
			o.Kinds[kind]++
		}
		return w.Write([]string{d.ID, unix(d.Collected), unix(d.Available), d.Mode, d.Sensor, d.Dwell,
			f(d.SNR), f(d.RCS), f(d.RCSSigma), f(d.Grazing), f(d.LookBearing), f(t.Aspect), strconv.Itoa(noise), kind,
			t.Entity, t.Class, f(t.Length), f(t.Width), f(t.Height), t.Domain, strconv.Itoa(len(it.Entities)), f(t.Speed), it.Note,
			f(d.RangeRate)})
	})
	w.Flush()
	if err = errors.Join(err, w.Error(), mw.Flush()); err != nil {
		return nil, err
	}
	names := make([]string, len(keep))
	for i, k := range keep {
		names[i] = hrr.FeatureNames[k]
	}
	b, _ := json.MarshalIndent(map[string]any{"feats": names, "side": hrr.SideNames, "scores": []string{"noise_rules", "noise_prob"},
		"length_true_aspect": []string{"length_m", "length_sd_m", "length_aspect10_m", "length_aspect10_sd_m"}, "chip_bins": hrr.ChipBins, "meta": MetaColumns}, "", " ")
	return o, errors.Join(
		os.WriteFile(filepath.Join(dir, "feats.json"), b, 0o644),
		WriteNPY(filepath.Join(dir, "chips.npy"), chips, o.N, hrr.ChipBins),
		WriteNPY(filepath.Join(dir, "side.npy"), side, o.N, len(hrr.SideNames)),
		WriteNPY(filepath.Join(dir, "feats.npy"), feats, o.N, len(keep)),
		WriteNPY(filepath.Join(dir, "scores.npy"), scores, o.N, 2),
		WriteNPY(filepath.Join(dir, "length_true_aspect.npy"), lengths, o.N, 4))
}

// MetaColumns are the columns of meta.csv. Times are Unix seconds; aspect_true
// is degrees from the true heading, empty if unknown; label_noise is 1 for a
// detection of no entity, whose kind noise_kind names; the entity's columns are
// of the first of its entities, empty for noise. noise_kind is the first word
// of the truth's note, note the whole note (fixed places of noise add
// " spot:..." to it); range_rate is m/s.
var MetaColumns = []string{"id", "collected", "available", "mode", "sensor", "dwell", "snr", "rcs", "rcs_sigma", "grazing",
	"look_bearing", "aspect_true", "label_noise", "noise_kind", "entity", "class", "length", "width", "height", "domain",
	"entities", "speed", "note", "range_rate"}

// featureColumns are the columns of hrr.FeatureNames that need no aspect.
func featureColumns() []int {
	var o []int
	for i, n := range hrr.FeatureNames {
		if n != "length_m" && n != "length_sd_m" {
			o = append(o, i)
		}
	}
	return o
}

// LookTruth is what the truth says of the entity behind a detection.
type LookTruth struct {
	Entity, Class, Domain string
	Length, Width, Height float64
	Speed                 float64 // m/s over the ground
	// Aspect in degrees from the true heading as hrr.Look has it: NaN for
	// noise and for entities slower than half a metre a second, whose heading
	// the truth does not give.
	Aspect  float64
	Heading float64 // degrees from north, NaN as Aspect
}

// Truth finds the first entity of an item of a detection and its heading then.
func Truth(r *Recording, it *Item) LookTruth {
	o := LookTruth{Aspect: math.NaN(), Heading: math.NaN(), Length: math.NaN(), Width: math.NaN(), Height: math.NaN(), Speed: math.NaN()}
	if len(it.Entities) == 0 || it.Detection == nil {
		return o
	}
	b := r.Beings[it.Entities[0]]
	if b == nil || len(b.States) == 0 {
		return o
	}
	d := it.Detection
	o.Entity, o.Class, o.Length, o.Width, o.Height = b.ID, b.Class, b.Length, b.Width, b.Height
	x := d.Collected.Sub(r.Start).Minutes()
	i := min(len(b.States)-1, max(0, int(x)))
	a := &b.States[i]
	o.Domain = wire.Kind(a.Domain).String()
	ve, vn := float64(a.VE), float64(a.VN)
	if i+1 < len(b.States) && !b.States[i+1].Away {
		c := &b.States[i+1]
		f := min(1, max(0, x-float64(i)))
		ve, vn = ve+f*(float64(c.VE)-ve), vn+f*(float64(c.VN)-vn)
	}
	o.Speed = math.Hypot(ve, vn)
	if a.Away || o.Speed < 0.5 {
		return o
	}
	o.Heading = math.Mod(math.Atan2(ve, vn)*180/math.Pi+360, 360)
	o.Aspect = math.Mod(d.LookBearing-o.Heading+720, 360)
	if o.Aspect > 180 {
		o.Aspect = 360 - o.Aspect
	}
	return o
}

// fold brings degrees to 0 to 180 as hrr.Look has the aspect.
func fold(a float64) float64 {
	a = math.Mod(math.Abs(a), 360)
	if a > 180 {
		a = 360 - a
	}
	return a
}

// WriteNPY writes rows × cols float32 as a NumPy file of format 1.0, little
// endian, that numpy.load reads.
func WriteNPY(path string, v []float32, rows, cols int) error {
	if len(v) != rows*cols {
		return fmt.Errorf("%s: %d values are not %d × %d", path, len(v), rows, cols)
	}
	h := fmt.Sprintf("{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }", rows, cols)
	// The magic, the version and the length of the header take 10 bytes; all
	// of it ends with a newline on a multiple of 64.
	pad := 64 - (10+len(h)+1)%64
	if pad == 64 {
		pad = 0
	}
	for range pad {
		h += " "
	}
	h += "\n"
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	bw.WriteString("\x93NUMPY\x01\x00")
	binary.Write(bw, binary.LittleEndian, uint16(len(h)))
	bw.WriteString(h)
	var b [4]byte
	for _, x := range v {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(x))
		bw.Write(b[:])
	}
	return errors.Join(bw.Flush(), f.Close())
}
