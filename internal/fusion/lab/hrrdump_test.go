package lab

import (
	"bytes"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/hrr"
)

// readDumpNPY reads what WriteNPY wrote, checking the header as numpy does.
func readDumpNPY(t *testing.T, path string) (rows, cols int, v []float32) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(b, []byte("\x93NUMPY\x01\x00")) {
		t.Fatalf("%s: no NumPy 1.0 magic", path)
	}
	n := int(binary.LittleEndian.Uint16(b[8:10]))
	h := string(b[10 : 10+n])
	if (10+n)%64 != 0 || h[len(h)-1] != '\n' {
		t.Fatalf("%s: the header of %d bytes does not end a line on 64", path, n)
	}
	if _, err := fmt.Sscanf(h, "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }", &rows, &cols); err != nil {
		t.Fatalf("%s: header %q: %v", path, h, err)
	}
	data := b[10+n:]
	if len(data) != 4*rows*cols {
		t.Fatalf("%s: %d bytes of data for %d × %d", path, len(data), rows, cols)
	}
	v = make([]float32, rows*cols)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return rows, cols, v
}

// TestDumpHRR dumps the small recording and checks that the files agree and
// that the scores of noise tell it from targets.
func TestDumpHRR(t *testing.T) {
	dir := t.TempDir()
	o, err := DumpHRR("testdata/levant.gob.zst", 0, dir)
	if err != nil {
		t.Fatal(err)
	}
	if o.N < 1000 || o.Noise == 0 {
		t.Fatalf("only %d detections with a profile, %d noise", o.N, o.Noise)
	}
	for name, cols := range map[string]int{"chips.npy": hrr.ChipBins, "side.npy": len(hrr.SideNames), "scores.npy": 2, "length_true_aspect.npy": 4} {
		r, c, v := readDumpNPY(t, filepath.Join(dir, name))
		if r != o.N || c != cols {
			t.Errorf("%s is %d × %d, not %d × %d", name, r, c, o.N, cols)
		}
		if name == "chips.npy" {
			for _, x := range v {
				if math.IsNaN(float64(x)) || x < 0 {
					t.Fatalf("a chip holds %v", x)
				}
			}
		}
	}
	f, err := os.Open(filepath.Join(dir, "meta.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != o.N+1 || len(rows[0]) != len(MetaColumns) {
		t.Fatalf("meta.csv has %d rows of %d columns", len(rows), len(rows[0]))
	}
	_, _, s := readDumpNPY(t, filepath.Join(dir, "scores.npy"))
	// The chance that noise scores above a target (the area under the ROC).
	for k, name := range []string{"noise_rules", "noise_prob"} {
		var noise, target []float64
		for i, row := range rows[1:] {
			if row[12] == "1" {
				noise = append(noise, float64(s[2*i+k]))
			} else {
				target = append(target, float64(s[2*i+k]))
			}
		}
		sort.Float64s(target)
		auc := 0.0
		for _, x := range noise {
			lo := sort.SearchFloat64s(target, x)
			hi := sort.Search(len(target), func(j int) bool { return target[j] > x })
			auc += (float64(lo) + float64(hi-lo)/2) / float64(len(target))
		}
		auc /= float64(len(noise))
		t.Logf("%s: area under the ROC %.3f over %d noise and %d targets", name, auc, len(noise), len(target))
		if auc < 0.9 {
			t.Errorf("%s tells noise from targets by an area under the ROC of only %.3f", name, auc)
		}
	}
}
