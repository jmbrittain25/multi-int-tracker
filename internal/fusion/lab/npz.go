package lab

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

// NPZ gathers arrays and writes them as one file that numpy.load reads with
// allow_pickle=False: a zip of .npy files, each little-endian and in C order.
type NPZ struct {
	names  []string
	arrays map[string]npyArray
}

type npyArray struct {
	descr string
	shape []int
	data  []byte
}

func NewNPZ() *NPZ { return &NPZ{arrays: map[string]npyArray{}} }

func (z *NPZ) put(name, descr string, shape []int, data any) {
	var b bytes.Buffer
	if err := binary.Write(&b, binary.LittleEndian, data); err != nil {
		panic(fmt.Sprintf("npz %s: %v", name, err)) // only fixed-size slices come here
	}
	if _, ok := z.arrays[name]; !ok {
		z.names = append(z.names, name)
	}
	z.arrays[name] = npyArray{descr, shape, b.Bytes()}
}

func (z *NPZ) F64(name string, v []float64) { z.put(name, "<f8", []int{len(v)}, v) }
func (z *NPZ) F32(name string, v []float32) { z.put(name, "<f4", []int{len(v)}, v) }
func (z *NPZ) I64(name string, v []int64)   { z.put(name, "<i8", []int{len(v)}, v) }
func (z *NPZ) I32(name string, v []int32)   { z.put(name, "<i4", []int{len(v)}, v) }
func (z *NPZ) I16(name string, v []int16)   { z.put(name, "<i2", []int{len(v)}, v) }
func (z *NPZ) I8(name string, v []int8)     { z.put(name, "|i1", []int{len(v)}, v) }

// F32s is a table of rows of the same length.
func (z *NPZ) F32s(name string, v []float32, cols int) {
	z.put(name, "<f4", []int{len(v) / cols, cols}, v)
}

func (z *NPZ) Bool(name string, v []bool) {
	b := make([]uint8, len(v))
	for i, x := range v {
		if x {
			b[i] = 1
		}
	}
	z.put(name, "|b1", []int{len(v)}, b)
}

// Strings are stored as fixed-width bytes (numpy dtype S), as wide as the longest.
func (z *NPZ) Strings(name string, v []string) {
	w := 1
	for _, s := range v {
		w = max(w, len(s))
	}
	b := make([]byte, w*len(v))
	for i, s := range v {
		copy(b[i*w:], s)
	}
	if _, ok := z.arrays[name]; !ok {
		z.names = append(z.names, name)
	}
	z.arrays[name] = npyArray{fmt.Sprintf("|S%d", w), []int{len(v)}, b}
}

// Save writes the file, first to a part that is renamed when complete.
func (z *NPZ) Save(path string) error {
	f, err := os.Create(path + ".part")
	if err != nil {
		return err
	}
	w := zip.NewWriter(f)
	names := append([]string(nil), z.names...)
	sort.Strings(names)
	for _, n := range names {
		a := z.arrays[n]
		h := &zip.FileHeader{Name: n + ".npy", Method: zip.Store}
		o, err := w.CreateHeader(h)
		if err == nil {
			err = writeNPY(o, a)
		}
		if err != nil {
			f.Close()
			return err
		}
	}
	if err := w.Close(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(path+".part", path)
}

func writeNPY(w io.Writer, a npyArray) error {
	dims := make([]string, len(a.shape))
	for i, d := range a.shape {
		dims[i] = fmt.Sprint(d)
	}
	shape := strings.Join(dims, ", ")
	if len(a.shape) == 1 {
		shape += ","
	}
	head := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", a.descr, shape)
	// Magic, version 1.0, header length; the whole header is padded to 64 bytes.
	pad := 64 - (10+len(head)+1)%64
	head += strings.Repeat(" ", pad%64) + "\n"
	var pre [10]byte
	copy(pre[:], "\x93NUMPY\x01\x00")
	binary.LittleEndian.PutUint16(pre[8:], uint16(len(head)))
	if _, err := w.Write(pre[:]); err != nil {
		return err
	}
	if _, err := io.WriteString(w, head); err != nil {
		return err
	}
	_, err := w.Write(a.data)
	return err
}

// Array is one array of an npz file as read: its numpy type, shape and the
// little-endian bytes in C order.
type Array struct {
	Descr string
	Shape []int
	Data  []byte
}

// ReadNPZ reads every array of a file that numpy.savez wrote, compressed or not.
func ReadNPZ(path string) (map[string]*Array, error) {
	r, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	o := map[string]*Array{}
	for _, f := range r.File {
		if !strings.HasSuffix(f.Name, ".npy") {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return nil, err
		}
		b, err := io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return nil, err
		}
		a, err := readNPY(b)
		if err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, f.Name, err)
		}
		o[strings.TrimSuffix(f.Name, ".npy")] = a
	}
	return o, nil
}

func readNPY(b []byte) (*Array, error) {
	if len(b) < 10 || string(b[:6]) != "\x93NUMPY" {
		return nil, fmt.Errorf("not an npy array")
	}
	var n, at int
	if b[6] == 1 {
		n, at = int(binary.LittleEndian.Uint16(b[8:])), 10
	} else {
		n, at = int(binary.LittleEndian.Uint32(b[8:])), 12
	}
	if at+n > len(b) {
		return nil, fmt.Errorf("short header")
	}
	head := string(b[at : at+n])
	a := &Array{Data: b[at+n:]}
	field := func(key string) string {
		i := strings.Index(head, "'"+key+"'")
		if i < 0 {
			return ""
		}
		s := strings.TrimLeft(head[i+len(key)+2:], ": ")
		return s
	}
	d := field("descr")
	if len(d) < 2 || d[0] != '\'' {
		return nil, fmt.Errorf("no descr in %q", head)
	}
	a.Descr = d[1 : 1+strings.Index(d[1:], "'")]
	if strings.HasPrefix(field("fortran_order"), "True") {
		return nil, fmt.Errorf("fortran order")
	}
	s := field("shape")
	s = s[strings.Index(s, "(")+1 : strings.Index(s, ")")]
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			var v int
			fmt.Sscan(p, &v)
			a.Shape = append(a.Shape, v)
		}
	}
	return a, nil
}

// Len is the number of values.
func (a *Array) Len() int {
	n := 1
	for _, d := range a.Shape {
		n *= d
	}
	return n
}

// Floats gives the values as float64, whatever their numeric type.
func (a *Array) Floats() []float64 {
	n := a.Len()
	o := make([]float64, n)
	b := a.Data
	switch a.Descr {
	case "<f8":
		for i := range o {
			o[i] = math.Float64frombits(binary.LittleEndian.Uint64(b[8*i:]))
		}
	case "<f4":
		for i := range o {
			o[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		}
	case "<i8":
		for i := range o {
			o[i] = float64(int64(binary.LittleEndian.Uint64(b[8*i:])))
		}
	case "<i4":
		for i := range o {
			o[i] = float64(int32(binary.LittleEndian.Uint32(b[4*i:])))
		}
	case "<i2":
		for i := range o {
			o[i] = float64(int16(binary.LittleEndian.Uint16(b[2*i:])))
		}
	case "|i1":
		for i := range o {
			o[i] = float64(int8(b[i]))
		}
	case "|b1", "|u1":
		for i := range o {
			o[i] = float64(b[i])
		}
	default:
		panic("npz: cannot read " + a.Descr + " as numbers")
	}
	return o
}

// Float32s gives float32 values without a copy through float64.
func (a *Array) Float32s() []float32 {
	if a.Descr != "<f4" {
		f := a.Floats()
		o := make([]float32, len(f))
		for i, v := range f {
			o[i] = float32(v)
		}
		return o
	}
	o := make([]float32, a.Len())
	for i := range o {
		o[i] = math.Float32frombits(binary.LittleEndian.Uint32(a.Data[4*i:]))
	}
	return o
}

// Ints gives the values as int.
func (a *Array) Ints() []int {
	f := a.Floats()
	o := make([]int, len(f))
	for i, v := range f {
		o[i] = int(v)
	}
	return o
}

// Strings reads fixed-width bytes (numpy dtype S).
func (a *Array) Strings() []string {
	var w int
	if _, err := fmt.Sscanf(a.Descr, "|S%d", &w); err != nil || w == 0 {
		panic("npz: not bytes: " + a.Descr)
	}
	o := make([]string, a.Len())
	for i := range o {
		o[i] = strings.TrimRight(string(a.Data[i*w:(i+1)*w]), "\x00")
	}
	return o
}
