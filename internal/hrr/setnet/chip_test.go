package setnet

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// chipCase is a look and its chip as data.py made them (testdata/chips.json,
// from `python3 scripts/multilook/data.py fixture`).
type chipCase struct {
	Row         int       `json:"row"`
	ProfileDB   []float32 `json:"profile_db"`
	NoiseDB     float32   `json:"noise_db"`
	RefBin      float32   `json:"ref_bin"`
	Bin         float32   `json:"bin_m"`
	Resolution  float32   `json:"resolution_m"`
	Aspect      *float32  `json:"aspect"`
	AspectSigma *float32  `json:"aspect_sigma"`
	Grazing     float32   `json:"grazing"`
	Bandwidth   float32   `json:"bandwidth"`
	RCS         float32   `json:"rcs"`
	SNR         float32   `json:"snr"`
	RangeRate   float32   `json:"range_rate"`
	Mode        string    `json:"mode"`
	Extent      float64   `json:"extent"`
	Chip        []float64 `json:"chip"`
	Scalars     []float64 `json:"scalars"`
}

// look is the case as the fusion would read it.
func (c *chipCase) look() multi.Look {
	nan := float32(math.NaN())
	or := func(p *float32) float64 {
		if p == nil {
			return float64(nan)
		}
		return float64(*p)
	}
	l := multi.Look{
		Aspect: or(c.Aspect), AspectSigma: or(c.AspectSigma), Grazing: float64(c.Grazing), Bandwidth: float64(c.Bandwidth),
		Bin: float64(c.Bin), Resolution: float64(c.Resolution), Noise: math.Pow(10, float64(c.NoiseDB)/10),
		RefBin: float64(c.RefBin), RCS: float64(c.RCS), SNR: float64(c.SNR), RangeRate: float64(c.RangeRate), Mode: c.Mode,
	}
	l.Power = make([]float64, len(c.ProfileDB))
	for i, v := range c.ProfileDB {
		l.Power[i] = math.Pow(10, float64(v)/10)
	}
	return l
}

func readChips(t testing.TB) []chipCase {
	b, err := os.ReadFile("testdata/chips.json")
	if err != nil {
		t.Fatal(err)
	}
	var cs []chipCase
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	return cs
}

// TestChipAsPython checks that Go makes the chips and numbers that data.py made.
func TestChipAsPython(t *testing.T) {
	cs := readChips(t)
	if len(cs) < 8 {
		t.Fatalf("only %d cases", len(cs))
	}
	for _, c := range cs {
		l := c.look()
		chip, ext := Chip(&l)
		if math.Abs(ext-c.Extent) > 1e-9*max(1, c.Extent) {
			t.Errorf("row %d: extent %g, python %g", c.Row, ext, c.Extent)
		}
		worst := 0.0
		for i, v := range chip {
			worst = max(worst, math.Abs(float64(v)-c.Chip[i]))
		}
		if worst > 1e-5 {
			t.Errorf("row %d: chip differs by %g", c.Row, worst)
		}
		for i, v := range Scalars(&l, ext) {
			if math.Abs(float64(v)-c.Scalars[i]) > 1e-5*max(1, math.Abs(c.Scalars[i])) {
				t.Errorf("row %d: number %d is %g, python %g", c.Row, i, v, c.Scalars[i])
			}
		}
	}
}

// TestChipOfNothing is a look with no profile: a chip of noise, no extent.
func TestChipOfNothing(t *testing.T) {
	l := multi.Look{Noise: 1, Bin: 0.5}
	chip, ext := Chip(&l)
	if ext != 0 || len(chip) != Channels*Cells {
		t.Fatalf("extent %g, %d cells", ext, len(chip))
	}
	for _, v := range chip {
		if v != 0 {
			t.Fatal("a look with no profile should give a flat chip")
		}
	}
}

// TestChipCentred puts two bright bins 10 m apart; the chip is centred between
// them and the extent is 10 m and a bin.
func TestChipCentred(t *testing.T) {
	l := multi.Look{Noise: 1, Bin: 0.5, Resolution: 0.75, RefBin: 64, Power: make([]float64, 128)}
	for i := range l.Power {
		l.Power[i] = 1
	}
	l.Power[70], l.Power[90] = 100, 100
	chip, ext := Chip(&l)
	if math.Abs(ext-10.5) > 1e-9 {
		t.Fatalf("extent %g, want 10.5", ext)
	}
	// the middle scale (1.5 m cells): bright cells at ±5 m, cells 28 and 35 (around 32)
	mid := chip[2*Cells : 3*Cells]
	if !(mid[28] > 0.5 && mid[35] > 0.5 && mid[32] < 0.01) {
		t.Fatalf("middle scale not centred: %v", mid[26:38])
	}
}
