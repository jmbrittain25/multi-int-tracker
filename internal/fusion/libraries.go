package fusion

import (
	"bytes"
	_ "embed"
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"sync"

	"github.com/klauspost/compress/zstd"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Libraries holds one library for each bandwidth that the radars use: a finer
// profile looks different.
type Libraries []*Library

// For picks the one made for the nearest bandwidth.
func (l Libraries) For(bandwidth float64) *Library {
	best := l[0]
	for _, x := range l {
		if math.Abs(math.Log(x.Bandwidth/bandwidth)) < math.Abs(math.Log(best.Bandwidth/bandwidth)) {
			best = x
		}
	}
	return best
}

func (l Libraries) Encode() ([]byte, error) {
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).Encode(l); err != nil {
		return nil, err
	}
	z, err := zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedBetterCompression))
	if err != nil {
		return nil, err
	}
	return z.EncodeAll(b.Bytes(), nil), nil
}

func DecodeLibraries(b []byte) (l Libraries, err error) {
	z, err := zstd.NewReader(nil)
	if err != nil {
		return nil, err
	}
	defer z.Close()
	if b, err = z.DecodeAll(b, nil); err != nil {
		return nil, err
	}
	return l, gob.NewDecoder(bytes.NewReader(b)).Decode(&l)
}

// BuildLibraries learns from a catalogue of labelled looks, a stream of
// feed.LabelledLook: one library for each bandwidth in it. No look may be at an
// entity that is to be recognised later.
func BuildLibraries(r io.Reader) (Libraries, error) {
	number := map[string]int{}
	for i, c := range Classes[:len(Classes)-1] {
		number[c.ID] = i
	}
	var o Libraries
	var sums [][][elBins][azBins]pageSum
	at := map[float64]int{}
	for d := gob.NewDecoder(r); ; {
		var l feed.LabelledLook
		if err := d.Decode(&l); err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("reading looks: %w", err)
		}
		c, ok := number[l.Class]
		if !ok || l.Side < 0 || l.Side >= azBins || l.Elevation < 0 || l.Elevation >= elBins || !(l.Spread > 0) || !(l.Bandwidth > 0) {
			return nil, fmt.Errorf("a look at class %q, side %d, elevation %d does not fit this library", l.Class, l.Side, l.Elevation)
		}
		b, ok := at[l.Bandwidth]
		if !ok {
			b = len(o)
			at[l.Bandwidth] = b
			o = append(o, &Library{Bandwidth: l.Bandwidth, Pages: make([][elBins][azBins]Page, len(number))})
			sums = append(sums, make([][elBins][azBins]pageSum, len(number)))
		}
		k := &Classes[c]
		sums[b][c][l.Elevation][l.Side].add(l.Sigma, l.Bin, 1/l.Spread, Projected(k.Length, k.Width, k.Height, l.Az, l.El), 1)
	}
	if len(o) == 0 {
		return nil, fmt.Errorf("there are no looks to learn from")
	}
	for b := range o {
		for c := range sums[b] {
			for e := range elBins {
				for a := range azBins {
					o[b].Pages[c][e][a] = sums[b][c][e][a].page()
				}
			}
		}
	}
	return o, nil
}

//go:embed physics.gob.zst
var physics []byte

// Physics is the library that comes with the program: `fusion library` made it.
var Physics = sync.OnceValue(func() Libraries {
	l, err := DecodeLibraries(physics)
	if err != nil {
		panic(err)
	}
	return l
})
