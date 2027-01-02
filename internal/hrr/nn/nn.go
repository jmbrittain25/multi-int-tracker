// Package nn runs the small networks that read one HRR chip, in plain Go, with
// no cgo and nothing from the network: a few one-dimensional convolutions, pools
// and dense layers, as scripts/hrr/train.py trains them and
// scripts/hrr/export.py writes them (docs/hotpath/LEARN.md).
//
// A model reads the chip of one detection and a few side numbers of it, and says
// four things: how likely the detection is noise, its coarse class, the log of
// the length of what it saw with a variance, and a short embedding, which is near
// for looks of the same entity. The same weights are in an ONNX file beside the
// Go one, for ONNX Runtime; the test here checks that both give the same.
package nn

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/models"
)

// Output is what a model says of one detection.
type Output struct {
	// NoiseLogit is the log odds that the detection is noise, calibrated for even
	// odds: as if noise and true detections came equally often. NoiseProb is its
	// probability. NoiseProbAt gives it for another mix.
	NoiseLogit, NoiseProb float32
	// Classes holds the probability of each of Model.Classes, as if the detection
	// is not noise.
	Classes []float32
	// LogLength is the natural log of the length in metres of what the detection
	// saw, and LogLengthVar its variance, as if it is not noise.
	LogLength, LogLengthVar float32
	// Embedding has unit length. Looks of one entity lie closer to each other
	// than to looks of others of its class; compare two by their dot product.
	Embedding []float32
}

// NoiseProbAt is the probability of noise where ratio noise detections come for
// each true one (0.1 to 10 in the studies).
func (o Output) NoiseProbAt(ratio float64) float64 {
	return 1 / (1 + math.Exp(-(float64(o.NoiseLogit) + math.Log(ratio))))
}

// Model is one trained network. It is safe for use by many goroutines.
type Model struct {
	Name    string // such as "cnn"
	Variant string // "base", or "aspect" if the side inputs end with AspectInputs
	// Version names the weights: the name and the start of the SHA-256 of the
	// file. Outputs should carry it, to say which model made them.
	Version string
	// ChipVersion names the way a chip is made from a profile, which the model
	// was trained on; a chip made another way gives nonsense.
	ChipVersion string
	ChipLen     int
	SideLen     int
	SideNames   []string
	Classes     []string
	EmbedLen    int
	// What it was trained on: the share of noise in the training part of the
	// recording, and the recording.
	TrainNoiseShare float64
	TrainedOn       string

	trunk                    []layer
	neck                     dense
	noise, class, length, em dense
	logvarMin, logvarMax     float32
	widest                   int // floats in the largest activation of the trunk
	scratch                  sync.Pool
}

const (
	opAffine = iota
	opConv
	opMaxPool
	opAvgPool
	opGlobalPool
)

// layer is one step of the trunk, which works on channels × bins.
type layer struct {
	kind               int
	scale, shift       float32 // affine
	in, out, k, stride int
	pad                int
	relu               bool
	w, b               []float32 // conv: w is out × in × k
}

type dense struct {
	in, out int
	relu    bool
	w, b    []float32 // w is out × in
}

var magic = []byte("HRRNN1\n")

type tensor struct {
	Offset int   `json:"offset"`
	Shape  []int `json:"shape"`
}

type opJSON struct {
	Op     string  `json:"op"`
	Scale  float32 `json:"scale"`
	Shift  float32 `json:"shift"`
	In     int     `json:"in"`
	Out    int     `json:"out"`
	K      int     `json:"k"`
	Stride int     `json:"stride"`
	Pad    int     `json:"pad"`
	ReLU   bool    `json:"relu"`
	W      *tensor `json:"w"`
	B      *tensor `json:"b"`
	// Length head only.
	LogvarMin float32 `json:"logvar_min"`
	LogvarMax float32 `json:"logvar_max"`
}

type header struct {
	Format          int               `json:"format"`
	Name            string            `json:"name"`
	Variant         string            `json:"variant"`
	ChipLen         int               `json:"chip_len"`
	ChipVersion     string            `json:"chip_version"`
	SideLen         int               `json:"side_len"`
	SideNames       []string          `json:"side_names"`
	Classes         []string          `json:"classes"`
	EmbedLen        int               `json:"embed_len"`
	TrainNoiseShare float64           `json:"train_noise_share"`
	TrainedOn       string            `json:"trained_on"`
	Trunk           []opJSON          `json:"trunk"`
	Neck            opJSON            `json:"neck"`
	Heads           map[string]opJSON `json:"heads"`
}

// Load reads a model from the bytes of a .hnn file.
func Load(b []byte) (*Model, error) {
	if !bytes.HasPrefix(b, magic) || len(b) < len(magic)+4 {
		return nil, fmt.Errorf("nn: not a model file")
	}
	n := int(binary.LittleEndian.Uint32(b[len(magic):]))
	start := len(magic) + 4
	if start+n > len(b) {
		return nil, fmt.Errorf("nn: header runs past the end")
	}
	var h header
	if err := json.Unmarshal(b[start:start+n], &h); err != nil {
		return nil, fmt.Errorf("nn: header: %w", err)
	}
	if h.Format != 1 {
		return nil, fmt.Errorf("nn: format %d, want 1", h.Format)
	}
	at := start + n
	at += (4 - at%4) % 4
	raw := b[at:]
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("nn: weights are not whole floats")
	}
	ws := make([]float32, len(raw)/4)
	for i := range ws {
		ws[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	get := func(t *tensor, want ...int) ([]float32, error) {
		if t == nil {
			return nil, fmt.Errorf("missing weights")
		}
		size := 1
		for _, s := range t.Shape {
			size *= s
		}
		if len(want) != len(t.Shape) {
			return nil, fmt.Errorf("shape %v, want %v", t.Shape, want)
		}
		for i := range want {
			if want[i] != t.Shape[i] {
				return nil, fmt.Errorf("shape %v, want %v", t.Shape, want)
			}
		}
		if t.Offset < 0 || t.Offset+size > len(ws) {
			return nil, fmt.Errorf("weights at %d+%d lie outside the file's %d", t.Offset, size, len(ws))
		}
		return ws[t.Offset : t.Offset+size : t.Offset+size], nil
	}
	sum := sha256.Sum256(b)
	m := &Model{Name: h.Name, Variant: h.Variant, Version: h.Name + "-" + hex.EncodeToString(sum[:])[:12],
		ChipVersion: h.ChipVersion, ChipLen: h.ChipLen, SideLen: h.SideLen, SideNames: h.SideNames, Classes: h.Classes,
		EmbedLen: h.EmbedLen, TrainNoiseShare: h.TrainNoiseShare, TrainedOn: h.TrainedOn}
	if m.ChipLen <= 0 || m.SideLen < 0 {
		return nil, fmt.Errorf("nn: chip of %d and side of %d", m.ChipLen, m.SideLen)
	}
	// Walk the trunk to check the shapes and find the widest activation.
	ch, bins := 1, m.ChipLen
	m.widest = bins
	pooled := false
	for i, o := range h.Trunk {
		l := layer{stride: max(o.Stride, 1), k: o.K, pad: o.Pad, relu: o.ReLU}
		switch o.Op {
		case "affine":
			l.kind, l.scale, l.shift = opAffine, o.Scale, o.Shift
		case "conv1d":
			l.kind, l.in, l.out = opConv, o.In, o.Out
			if o.In != ch || o.K <= 0 {
				return nil, fmt.Errorf("nn: op %d: conv of %d channels after %d", i, o.In, ch)
			}
			var err error
			if l.w, err = get(o.W, o.Out, o.In, o.K); err != nil {
				return nil, fmt.Errorf("nn: op %d: %w", i, err)
			}
			if l.b, err = get(o.B, o.Out); err != nil {
				return nil, fmt.Errorf("nn: op %d: %w", i, err)
			}
			ch, bins = o.Out, (bins+2*o.Pad-o.K)/l.stride+1
		case "maxpool", "avgpool":
			l.kind = opMaxPool
			if o.Op == "avgpool" {
				l.kind = opAvgPool
			}
			if o.K <= 0 {
				return nil, fmt.Errorf("nn: op %d: pool of %d", i, o.K)
			}
			bins = (bins-o.K)/l.stride + 1
		case "globalpool":
			l.kind = opGlobalPool
			pooled = true
		default:
			return nil, fmt.Errorf("nn: op %d: unknown %q", i, o.Op)
		}
		if bins <= 0 {
			return nil, fmt.Errorf("nn: op %d leaves no bins", i)
		}
		m.widest = max(m.widest, ch*bins)
		m.trunk = append(m.trunk, l)
		if pooled && i != len(h.Trunk)-1 {
			return nil, fmt.Errorf("nn: the global pool must end the trunk")
		}
	}
	if !pooled {
		return nil, fmt.Errorf("nn: no global pool")
	}
	mkDense := func(name string, o opJSON, in int) (dense, error) {
		d := dense{in: o.In, out: o.Out, relu: o.ReLU}
		if o.In != in {
			return d, fmt.Errorf("nn: %s takes %d, gets %d", name, o.In, in)
		}
		var err error
		if d.w, err = get(o.W, o.Out, o.In); err != nil {
			return d, fmt.Errorf("nn: %s: %w", name, err)
		}
		if d.b, err = get(o.B, o.Out); err != nil {
			return d, fmt.Errorf("nn: %s: %w", name, err)
		}
		return d, nil
	}
	var err error
	if m.neck, err = mkDense("neck", h.Neck, 2*ch+m.SideLen); err != nil {
		return nil, err
	}
	hid := m.neck.out
	for _, x := range []struct {
		name string
		d    *dense
		out  int
	}{{"noise", &m.noise, 1}, {"class", &m.class, len(m.Classes)}, {"length", &m.length, 2}, {"embed", &m.em, m.EmbedLen}} {
		o, ok := h.Heads[x.name]
		if !ok {
			return nil, fmt.Errorf("nn: no %s head", x.name)
		}
		if *x.d, err = mkDense(x.name, o, hid); err != nil {
			return nil, err
		}
		if x.d.out != x.out {
			return nil, fmt.Errorf("nn: %s head gives %d, want %d", x.name, x.d.out, x.out)
		}
	}
	lh := h.Heads["length"]
	m.logvarMin, m.logvarMax = lh.LogvarMin, lh.LogvarMax
	if m.logvarMin >= m.logvarMax {
		m.logvarMin, m.logvarMax = -30, 30
	}
	m.scratch.New = func() any { return m.newScratch() }
	return m, nil
}

// LoadFile reads a model from a .hnn file.
func LoadFile(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Load(b)
}

// Named loads a built-in model of internal/hrr/models by its name.
func Named(name string) (*Model, error) {
	b, err := models.Get(name)
	if err != nil {
		return nil, fmt.Errorf("nn: no model %q: %w", name, err)
	}
	return Load(b)
}

var (
	defOnce  sync.Once
	defModel *Model
)

// Default is the model that ships in internal/hrr/models (models.Default),
// loaded once.
func Default() *Model {
	defOnce.Do(func() {
		m, err := Named(models.Default)
		if err != nil {
			panic(err) // the file is built in and tested
		}
		defModel = m
	})
	return defModel
}

type scratch struct {
	a, b   []float32
	joined []float32
	hidden []float32
}

func (m *Model) newScratch() *scratch {
	return &scratch{a: make([]float32, m.widest), b: make([]float32, m.widest),
		joined: make([]float32, m.neck.in), hidden: make([]float32, m.neck.out)}
}

// Run reads one chip and its side inputs, of lengths ChipLen and SideLen. It
// panics if they are not.
func (m *Model) Run(chip, side []float32) Output {
	var o Output
	o.Classes = make([]float32, len(m.Classes))
	o.Embedding = make([]float32, m.EmbedLen)
	m.RunInto(chip, side, &o)
	return o
}

// RunInto is Run that reuses the slices of o when they are long enough.
func (m *Model) RunInto(chip, side []float32, o *Output) {
	if len(chip) != m.ChipLen || len(side) != m.SideLen {
		panic(fmt.Sprintf("nn: %s takes a chip of %d and %d side inputs, got %d and %d", m.Name, m.ChipLen, m.SideLen, len(chip), len(side)))
	}
	s := m.scratch.Get().(*scratch)
	defer m.scratch.Put(s)
	x, y := s.a, s.b
	ch, bins := 1, len(chip)
	copy(x, chip)
	for i := range m.trunk {
		l := &m.trunk[i]
		switch l.kind {
		case opAffine:
			for j := range ch * bins {
				x[j] = x[j]*l.scale + l.shift
			}
			continue
		case opConv:
			bins = conv1d(x[:ch*bins], y, ch, bins, l)
			ch = l.out
		case opMaxPool, opAvgPool:
			bins = pool(x[:ch*bins], y, ch, bins, l)
		case opGlobalPool:
			j := s.joined
			for c := range ch {
				row := x[c*bins : (c+1)*bins]
				sum, top := float32(0), row[0]
				for _, v := range row {
					sum += v
					top = max(top, v)
				}
				j[c], j[ch+c] = sum/float32(bins), top
			}
			continue
		}
		x, y = y, x
	}
	copy(s.joined[m.neck.in-m.SideLen:], side)
	h := s.hidden
	m.neck.apply(s.joined, h)

	var one [2]float32
	m.noise.apply(h, one[:1])
	o.NoiseLogit = one[0]
	o.NoiseProb = float32(1 / (1 + math.Exp(-float64(one[0]))))

	o.Classes = grow(o.Classes, len(m.Classes))
	m.class.apply(h, o.Classes)
	softmax(o.Classes)

	m.length.apply(h, one[:2])
	o.LogLength = one[0]
	o.LogLengthVar = float32(math.Exp(float64(min(max(one[1], m.logvarMin), m.logvarMax))))

	o.Embedding = grow(o.Embedding, m.EmbedLen)
	m.em.apply(h, o.Embedding)
	var n float64
	for _, v := range o.Embedding {
		n += float64(v) * float64(v)
	}
	k := float32(1 / math.Sqrt(n+1e-12))
	for i := range o.Embedding {
		o.Embedding[i] *= k
	}
}

func grow(s []float32, n int) []float32 {
	if cap(s) < n {
		return make([]float32, n)
	}
	return s[:n]
}

// conv1d: x is in × bins, y gets out × (new bins); weights out × in × k.
func conv1d(x, y []float32, in, bins int, l *layer) int {
	n := (bins+2*l.pad-l.k)/l.stride + 1
	for o := range l.out {
		row := y[o*n : (o+1)*n]
		for t := range row {
			row[t] = l.b[o]
		}
		for c := range in {
			xc := x[c*bins : (c+1)*bins]
			ws := l.w[(o*in+c)*l.k : (o*in+c+1)*l.k]
			for j, w := range ws {
				// Bins t of the output read bin t*stride - pad + j of the input.
				off := j - l.pad
				lo := 0
				if off < 0 {
					lo = (-off + l.stride - 1) / l.stride
				}
				hi := n
				if last := (bins - 1 - off) / l.stride; bins-1-off < 0 {
					hi = 0
				} else if last+1 < hi {
					hi = last + 1
				}
				if lo >= hi {
					continue
				}
				if l.stride == 1 {
					axpy(row[lo:hi], xc[lo+off:hi+off], w)
				} else {
					for t := lo; t < hi; t++ {
						row[t] += w * xc[t*l.stride+off]
					}
				}
			}
		}
		if l.relu {
			for t, v := range row {
				row[t] = max(v, 0)
			}
		}
	}
	return n
}

// axpy adds w·x to y, four at a time.
func axpy(y, x []float32, w float32) {
	x = x[:len(y)]
	i := 0
	for ; i+4 <= len(y); i += 4 {
		y4, x4 := y[i:i+4:i+4], x[i:i+4:i+4]
		y4[0] += w * x4[0]
		y4[1] += w * x4[1]
		y4[2] += w * x4[2]
		y4[3] += w * x4[3]
	}
	for ; i < len(y); i++ {
		y[i] += w * x[i]
	}
}

func pool(x, y []float32, ch, bins int, l *layer) int {
	n := (bins-l.k)/l.stride + 1
	for c := range ch {
		xc := x[c*bins : (c+1)*bins]
		row := y[c*n : (c+1)*n]
		for t := range row {
			w := xc[t*l.stride : t*l.stride+l.k]
			if l.kind == opMaxPool {
				v := w[0]
				for _, u := range w[1:] {
					v = max(v, u)
				}
				row[t] = v
			} else {
				var s float32
				for _, u := range w {
					s += u
				}
				row[t] = s / float32(l.k)
			}
		}
	}
	return n
}

func (d *dense) apply(x, y []float32) {
	x = x[:d.in]
	for o := range d.out {
		w := d.w[o*d.in : (o+1)*d.in]
		s := d.b[o]
		for i, v := range x {
			s += w[i] * v
		}
		if d.relu {
			s = max(s, 0)
		}
		y[o] = s
	}
}

func softmax(p []float32) {
	if len(p) == 0 {
		return
	}
	top := p[0]
	for _, v := range p {
		top = max(top, v)
	}
	var s float64
	for i, v := range p {
		e := math.Exp(float64(v - top))
		p[i] = float32(e)
		s += e
	}
	for i := range p {
		p[i] = float32(float64(p[i]) / s)
	}
}

// AspectInputs are the four side inputs that a model of the "aspect" variant
// takes after the others: what the tracker believes of the aspect, from the
// bearing from the target to the radar (degrees), the course of the track
// (radians from north) and its sigma (radians). Without a course (known false):
// 0, 0, 1, 0. scripts/hrr/data.py aspect_inputs does the same.
func AspectInputs(lookBearingDeg, course, sigma float64, known bool) [4]float32 {
	if !known || math.IsNaN(course) || math.IsNaN(lookBearingDeg) {
		return [4]float32{0, 0, 1, 0}
	}
	a := lookBearingDeg*math.Pi/180 - course
	sd := min(sigma*180/math.Pi, 90)
	if math.IsNaN(sd) {
		sd = 90
	}
	return [4]float32{float32(math.Abs(math.Cos(a))), float32(math.Abs(math.Sin(a))), float32(sd / 90), 1}
}
