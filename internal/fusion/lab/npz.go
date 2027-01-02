package lab

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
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
