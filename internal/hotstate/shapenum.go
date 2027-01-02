package hotstate

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
)

// ShapeNumbers are the numbers of the shape of a profile that length-shape adds
// to the length, from internal/hrr. On the base run they told entities apart
// best after the length (docs/hotpath/RCS.md): the share of the energy near the
// strongest point, the kurtosis, the entropy and the symmetry of the energy
// along range. None depends on the strength, so RCS that wanders does not move
// them. They do depend on the side, so each is kept with a wide variance.
var shapeNames = [4]string{"top_share", "log_kurtosis", "entropy", "symmetry"}

// shapeSD is one sigma of a number from look to look by judgement, to start
// from before a track has seen enough.
var shapeSD = [4]float64{1, 0.5, 0.12, 0.15}

// shapeM0 is the mean of anything, to start from.
var shapeM0 = [4]float64{0, 1, 0.7, 0.5}

func shapeOf(f *hrr.Features) (o [4]float64) {
	t := clamp(f.TopShare, 0.02, 0.98)
	o = [4]float64{math.Log(t / (1 - t)), math.Log(math.Max(f.Kurtosis, 1)), f.Entropy, f.Symmetry}
	for i, x := range o {
		if math.IsNaN(x) {
			o[i] = math.NaN()
		}
	}
	return o
}

// level is a running mean and spread of one number in a track.
type level struct {
	n       int
	mean, m float64 // m is the sum of squared deviations
}

func (l *level) add(x float64) {
	l.n++
	d := x - l.mean
	l.mean += d / float64(l.n)
	l.m += d * (x - l.mean)
}

// sd starts from sd0 with the weight of five looks.
func (l *level) sd(sd0 float64) float64 {
	const n0 = 5
	return math.Sqrt((l.m + n0*sd0*sd0) / float64(l.n-1+n0))
}

func (l *level) join(o level) {
	if o.n == 0 {
		return
	}
	if l.n == 0 {
		*l = o
		return
	}
	n := l.n + o.n
	d := o.mean - l.mean
	l.mean += d * float64(o.n) / float64(n)
	l.m += o.m + d*d*float64(l.n)*float64(o.n)/float64(n)
	l.n = n
}

// append writes the level in 5 bytes: mean in 1/1000 (int16), sd in 1/100
// (uint16), looks up to 255.
func (l *level) append(b []byte) []byte {
	sd := 0.0
	if l.n > 1 {
		sd = math.Sqrt(l.m / float64(l.n-1))
	}
	b = binary.LittleEndian.AppendUint16(b, uint16(int16(clamp(l.mean*1000, -32768, 32767))))
	b = binary.LittleEndian.AppendUint16(b, uint16(clamp(sd*100, 0, 65535)))
	return append(b, byte(min(l.n, 255)))
}

func (l *level) read(b []byte) ([]byte, error) {
	if len(b) < 5 {
		return nil, fmt.Errorf("hotstate: a shape number of %d bytes, not 5", len(b))
	}
	l.mean = float64(int16(binary.LittleEndian.Uint16(b))) / 1000
	sd := float64(binary.LittleEndian.Uint16(b[2:])) / 100
	l.n = int(b[4])
	l.m = sd * sd * float64(max(l.n-1, 0))
	return b[5:], nil
}

func (s *lengthState) compareShape(m *measured) float64 {
	v := 0.0
	for i, x := range m.shape {
		t := &s.shapes[i]
		if math.IsNaN(x) || t.n == 0 {
			continue
		}
		pm, psd := s.l.shapes[m.kind][i].stats(20, shapeM0[i], 2*shapeSD[i], shapeSD[i])
		sd := t.sd(shapeSD[i])
		v += gauss(x-t.mean, sd*math.Sqrt(1+1/float64(t.n))) - gauss(x-pm, psd)
	}
	return v
}

func (s *lengthState) takeShape(m *measured) {
	for i, x := range m.shape {
		if !math.IsNaN(x) {
			s.shapes[i].add(x)
			s.l.shapes[m.kind][i].add(x)
		}
	}
}
