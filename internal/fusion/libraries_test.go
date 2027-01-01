package fusion

import (
	"bytes"
	"encoding/gob"
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

func TestBuildLibraries(t *testing.T) {
	stream := func(ls ...feed.LabelledLook) *bytes.Buffer {
		var b bytes.Buffer
		e := gob.NewEncoder(&b)
		for i := range ls {
			if err := e.Encode(&ls[i]); err != nil {
				t.Fatal(err)
			}
		}
		return &b
	}
	look := feed.LabelledLook{Class: "car", Side: 3, Elevation: 2, Az: 15, El: 37, Frequency: 9.8e9, Bandwidth: 3e8, Sigma: []float64{0, 40, 60, 0}, Bin: 0.4, Spread: 1}
	fine := look
	fine.Bandwidth = 6e8
	l, err := BuildLibraries(stream(look, look, fine))
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Sets) != 2 || l.Sets[0].Bandwidth != 3e8 || l.Sets[1].Bandwidth != 6e8 {
		t.Fatalf("%d libraries", len(l.Sets))
	}
	if p := l.Sets[0].Pages[0][2][3]; p.N != 2 || math.Abs(p.Mean-20) > 0.01 {
		t.Errorf("the page has %v looks and a mean of %v dBsm", p.N, p.Mean)
	}
	odd := look
	odd.Class = "submarine"
	far := look
	far.Side = feed.Sides
	for _, b := range []*bytes.Buffer{stream(), stream(odd), stream(far), bytes.NewBufferString("no looks")} {
		if _, err := BuildLibraries(b); err == nil {
			t.Error("made a library of nothing sensible")
		}
	}
}
