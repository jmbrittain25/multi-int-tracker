package fusion

import (
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

func TestAttributes(t *testing.T) {
	a := NewAttributes()
	fill := func(rcs float64, bins, n int) *attrState {
		s := a.New().(*attrState)
		for i := range n {
			s.Take(sized(rcs, float64(40*i%180), bins), 0, 0.1)
		}
		return s
	}
	big, small := fill(45, 30, 8), fill(10, 4, 8)
	if x, y := big.Compare(sized(45, 20, 30), 0, 0.1), big.Compare(sized(10, 20, 4), 0, 0.1); x <= 0 || y >= 0 {
		t.Errorf("a big ship scores %.2f for its like and %.2f for a boat", x, y)
	}
	if x, y := big.Alike(fill(45, 30, 3)), big.Alike(small); x <= 0 || y >= 0 {
		t.Errorf("a big ship scores %.2f with its like and %.2f with a boat", x, y)
	}
	if a.New().Compare(sized(45, 20, 30), 0, 0.1) != 0 {
		t.Error("a state that has seen nothing has an opinion")
	}
	_, lb, _ := big.Say()
	_, ls, _ := small.Say()
	if lb < 3*ls {
		t.Errorf("lengths of %.0f and %.0f m", lb, ls)
	}
	b, err := big.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	o, err := a.Receive(b)
	if err != nil {
		t.Fatal(err)
	}
	d := sized(30, 70, 10)
	if x, y := big.Compare(d, 0, 0.1), o.Compare(d, 0, 0.1); math.Abs(x-y) > 1e-3 {
		t.Errorf("scores %.4f here and %.4f after a handoff of %d bytes", x, y, len(b))
	}
	n := big.n
	big.Join(small)
	if big.n != n+small.n || big.r > 45 || big.r < 10 {
		t.Errorf("a join has %d looks and a level of %.1f dBsm", big.n, big.r)
	}
}

// sized is a detection with a profile of bins even bins of half a metre.
func sized(rcs, az float64, bins int) *feed.Detection {
	d := profiled(rcs, az, 3e8)
	total := math.Pow(10, rcs/10)
	for i := range d.HRR.Profile {
		v := 1e-3
		if i >= 20-bins/2 && i < 20-bins/2+bins {
			v = total / float64(bins)
		}
		d.HRR.Profile[i] = float32(10 * math.Log10(v))
	}
	d.HRR.Resolution = 0.6
	return d
}
