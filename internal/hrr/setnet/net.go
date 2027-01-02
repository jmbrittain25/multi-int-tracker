package setnet

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
)

// A net file is what scripts/multilook/learned_export.py writes:
//
//	hrr-setnet 1\n
//	a header of JSON, Header, on one line\n
//	the tensors of the header, in its order, as little-endian float32
//
// The same nets are kept as ONNX beside it (models/*.onnx), for those who run
// them elsewhere.
const magic = "hrr-setnet 1\n"

// Header is what a net file says of itself.
type Header struct {
	Kind    string    `json:"kind"` // "set" or "single"
	Classes []string  `json:"classes"`
	Prior   []float64 `json:"prior"` // of the classes, as the net was taught
	Scalars []string  `json:"scalars"`
	Scales  []float64 `json:"scales"`
	Cells   int       `json:"cells"`
	// Same is a logistic fit of the odds that two summaries are of one entity,
	// on pairs of seed 3: w · features + bias, less PriorLogOdds of those pairs.
	Same    SameFit  `json:"same"`
	Tensors []Tensor `json:"tensors"`
	Note    string   `json:"note,omitempty"`
}

// SameFit is the fit that Same uses.
type SameFit struct {
	Features     []string  `json:"features"`
	W            []float64 `json:"w"`
	Bias         float64   `json:"bias"`
	PriorLogOdds float64   `json:"prior_log_odds"`
}

// Tensor is one named array of the net.
type Tensor struct {
	Name  string `json:"name"`
	Shape []int  `json:"shape"`
	data  []float32
}

func (t *Tensor) size() int {
	n := 1
	for _, s := range t.Shape {
		n *= s
	}
	return n
}

// Net is a net read from its file.
type Net struct {
	Header
	t map[string]*Tensor
}

// Read reads a net file.
func Read(b []byte) (*Net, error) {
	if !bytes.HasPrefix(b, []byte(magic)) {
		return nil, fmt.Errorf("setnet: not a net file")
	}
	r := bufio.NewReader(bytes.NewReader(b[len(magic):]))
	line, err := r.ReadBytes('\n')
	if err != nil {
		return nil, fmt.Errorf("setnet: header: %w", err)
	}
	n := &Net{t: map[string]*Tensor{}}
	if err := json.Unmarshal(line, &n.Header); err != nil {
		return nil, fmt.Errorf("setnet: header: %w", err)
	}
	for i := range n.Tensors {
		t := &n.Tensors[i]
		buf := make([]byte, 4*t.size())
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, fmt.Errorf("setnet: tensor %s: %w", t.Name, err)
		}
		t.data = make([]float32, t.size())
		for j := range t.data {
			t.data[j] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*j:]))
		}
		n.t[t.Name] = t
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return nil, fmt.Errorf("setnet: bytes after the last tensor")
	}
	if n.Cells != Cells || len(n.Scalars) != NScalar || len(n.Scales) != len(scales) {
		return nil, fmt.Errorf("setnet: the file is for chips of another layout")
	}
	for i, s := range scales {
		if n.Scales[i] != s {
			return nil, fmt.Errorf("setnet: the file is for chips of other scales")
		}
	}
	return n, nil
}

func (n *Net) w(name string) []float32 {
	t, ok := n.t[name]
	if !ok {
		panic("setnet: no tensor " + name)
	}
	return t.data
}

// conv1d is a 1D convolution of x (cin channels of length l) by w (cout x cin
// x k) with bias b. Each output position gathers its patch (zero beyond the
// ends) and takes its dot product with each filter.
func conv1d(x []float32, cin, l int, w, b []float32, cout, k, stride, pad int) ([]float32, int) {
	lo := (l+2*pad-k)/stride + 1
	y := make([]float32, cout*lo)
	patch := make([]float32, cin*k)
	for p := range lo {
		at := p*stride - pad
		for i := range cin {
			xi := x[i*l : (i+1)*l]
			pi := patch[i*k : (i+1)*k]
			for j := range pi {
				if q := at + j; q >= 0 && q < l {
					pi[j] = xi[q]
				} else {
					pi[j] = 0
				}
			}
		}
		for o := range cout {
			y[o*lo+p] = b[o] + dot(w[o*cin*k:(o+1)*cin*k], patch)
		}
	}
	return y, lo
}

// dot is the dot product of a and b, which are as long as a.
func dot(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// linear is W x + b, W out x in as torch keeps it.
func linear(x, w, b []float32, out int) []float32 {
	in := len(x)
	y := make([]float32, out)
	for o := range out {
		y[o] = b[o] + dot(w[o*in:(o+1)*in], x)
	}
	return y
}

func relu(x []float32) []float32 {
	for i, v := range x {
		if v < 0 {
			x[i] = 0
		}
	}
	return x
}

func layerNorm(x, g, b []float32) []float32 {
	var mean, v float64
	for _, a := range x {
		mean += float64(a)
	}
	mean /= float64(len(x))
	for _, a := range x {
		d := float64(a) - mean
		v += d * d
	}
	v /= float64(len(x))
	s := 1 / math.Sqrt(v+1e-5)
	y := make([]float32, len(x))
	for i, a := range x {
		y[i] = float32((float64(a)-mean)*s)*g[i] + b[i]
	}
	return y
}

// softmax in place.
func softmax(x []float32) {
	m := float32(math.Inf(-1))
	for _, v := range x {
		m = max(m, v)
	}
	var s float64
	for i, v := range x {
		e := math.Exp(float64(v - m))
		x[i] = float32(e)
		s += e
	}
	for i := range x {
		x[i] = float32(float64(x[i]) / s)
	}
}

// encode reads one look: its chip and its numbers, to a token.
func (n *Net) encode(chip, scal []float32) []float32 {
	x, l := conv1d(chip, Channels, Cells, n.w("enc.c1.weight"), n.w("enc.c1.bias"), 16, 5, 1, 2)
	x, l = conv1d(relu(x), 16, l, n.w("enc.c2.weight"), n.w("enc.c2.bias"), 32, 5, 2, 2)
	x, l = conv1d(relu(x), 32, l, n.w("enc.c3.weight"), n.w("enc.c3.bias"), 32, 5, 2, 2)
	x, _ = conv1d(relu(x), 32, l, n.w("enc.c4.weight"), n.w("enc.c4.bias"), 32, 3, 2, 1)
	relu(x)
	mu, sd := n.w("enc.mu"), n.w("enc.sd")
	for i, v := range scal {
		x = append(x, (v-mu[i])/sd[i])
	}
	h := relu(linear(x, n.w("enc.f1.weight"), n.w("enc.f1.bias"), 96))
	return linear(h, n.w("enc.f2.weight"), n.w("enc.f2.bias"), d)
}

const (
	d     = 64
	heads = 4
	ff    = 128
	embed = 32
)

// Output is what a net gives for a set of looks.
type Output struct {
	Logits []float32   // of the classes: of the set, or of each look (single)
	Reg    []float32   // mean log length, its log variance, mean log width, its log variance
	Embed  []float32   // of the set; nil for the single-look net
	Noise  []float32   // logit that each look is a false alarm
	Looks  [][]float32 // single-look net: logits of each look
	LReg   [][]float32 // single-look net: Reg of each look
}

// Forward runs the net on the chips and numbers of a set of looks.
func (n *Net) Forward(chips, scal [][]float32) Output {
	tok := make([][]float32, len(chips))
	for i := range chips {
		tok[i] = n.encode(chips[i], scal[i])
	}
	if n.Kind == "single" {
		return n.single(tok)
	}
	return n.set(tok)
}

func (n *Net) single(tok [][]float32) Output {
	var o Output
	for _, t := range tok {
		h := relu(linear(relu(t), n.w("h.weight"), n.w("h.bias"), d))
		o.Looks = append(o.Looks, linear(h, n.w("cls.weight"), n.w("cls.bias"), len(n.Classes)))
		o.LReg = append(o.LReg, linear(h, n.w("reg.weight"), n.w("reg.bias"), 4))
		o.Noise = append(o.Noise, linear(h, n.w("noise.weight"), n.w("noise.bias"), 1)[0])
	}
	return o
}

func (n *Net) set(x [][]float32) Output {
	N := len(x)
	dk := d / heads
	scale := float32(1 / math.Sqrt(float64(dk)))
	att := make([]float32, N)
	for b := 0; ; b++ {
		p := fmt.Sprintf("blocks.%d.", b)
		if _, ok := n.t[p+"q.weight"]; !ok {
			break
		}
		q, k, v := make([][]float32, N), make([][]float32, N), make([][]float32, N)
		for i := range x {
			y := layerNorm(x[i], n.w(p+"n1.weight"), n.w(p+"n1.bias"))
			q[i] = linear(y, n.w(p+"q.weight"), n.w(p+"q.bias"), d)
			k[i] = linear(y, n.w(p+"k.weight"), n.w(p+"k.bias"), d)
			v[i] = linear(y, n.w(p+"v.weight"), n.w(p+"v.bias"), d)
		}
		for i := range x {
			cat := make([]float32, d)
			for h := range heads {
				qi := q[i][h*dk : (h+1)*dk]
				for j := range N {
					kj := k[j][h*dk : (h+1)*dk]
					var s float32
					for c, qv := range qi {
						s += qv * kj[c]
					}
					att[j] = s * scale
				}
				softmax(att)
				for j := range N {
					a := att[j]
					vj := v[j][h*dk : (h+1)*dk]
					for c := range dk {
						cat[h*dk+c] += a * vj[c]
					}
				}
			}
			o := linear(cat, n.w(p+"o.weight"), n.w(p+"o.bias"), d)
			for c := range d {
				x[i][c] += o[c]
			}
			y := layerNorm(x[i], n.w(p+"n2.weight"), n.w(p+"n2.bias"))
			f := linear(relu(linear(y, n.w(p+"f1.weight"), n.w(p+"f1.bias"), ff)), n.w(p+"f2.weight"), n.w(p+"f2.bias"), d)
			for c := range d {
				x[i][c] += f[c]
			}
		}
	}
	var o Output
	pool := make([]float32, N)
	t := make([][]float32, N)
	for i := range x {
		t[i] = layerNorm(x[i], n.w("nf.weight"), n.w("nf.bias"))
		o.Noise = append(o.Noise, linear(t[i], n.w("noise.weight"), n.w("noise.bias"), 1)[0])
		pool[i] = linear(t[i], n.w("pool.weight"), n.w("pool.bias"), 1)[0]
	}
	softmax(pool)
	cat := make([]float32, 2*d)
	for c := range d {
		cat[d+c] = float32(math.Inf(-1))
	}
	for i := range t {
		for c := range d {
			cat[c] += pool[i] * t[i][c]
			cat[d+c] = max(cat[d+c], t[i][c])
		}
	}
	h := relu(linear(cat, n.w("h.weight"), n.w("h.bias"), 128))
	o.Logits = linear(h, n.w("cls.weight"), n.w("cls.bias"), len(n.Classes))
	o.Reg = linear(h, n.w("reg.weight"), n.w("reg.bias"), 4)
	e := linear(h, n.w("emb.weight"), n.w("emb.bias"), embed)
	var s float64
	for _, v := range e {
		s += float64(v) * float64(v)
	}
	s = 1 / math.Sqrt(s+1e-12)
	for i := range e {
		e[i] = float32(float64(e[i]) * s)
	}
	o.Embed = e
	return o
}
