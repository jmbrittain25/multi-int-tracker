package fusion

import (
	"bytes"
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

func TestLibraryFile(t *testing.T) {
	l := Generic()
	b, err := l.Encode()
	if err != nil {
		t.Fatal(err)
	}
	r, err := ReadLibraries(b)
	if err != nil {
		t.Fatal(err)
	}
	if r.ID() != l.ID() || r.Info.Origin != OriginGeneric || len(r.Sets) != len(Bandwidths) {
		t.Fatalf("read %s, %s with %d bandwidths; wrote %s", r.ID(), r.Info.Origin, len(r.Sets), l.ID())
	}
	for i, s := range l.Sets {
		if s.Pages[3][2][7] != r.Sets[i].Pages[3][2][7] {
			t.Fatalf("a page changed on the way: %+v and %+v", s.Pages[3][2][7].Mean, r.Sets[i].Pages[3][2][7].Mean)
		}
	}
	// The ID is of the numbers, not of when or why.
	again := NewLibraries(r.Sets, LibraryInfo{Origin: "elsewhere", Note: "another note"})
	if again.ID() != l.ID() {
		t.Error("the same numbers got another ID")
	}
	other := l.Wrong(2, 1)
	if other.ID() == l.ID() || other.Info.Parent != l.ID() {
		t.Error("other numbers kept the ID, or lost their parent")
	}
	bad := bytes.Clone(b)
	bad[len(bad)-100] ^= 0x40
	if _, err := ReadLibraries(bad); err == nil {
		t.Error("a damaged file was read")
	}
	if _, err := ReadLibraries(b[:len(b)-4]); err == nil {
		t.Error("a short file was read")
	}
	if _, err := ReadLibraries([]byte("no library")); err == nil {
		t.Error("read a library from nothing")
	}
	// A library of the first version is still read.
	sim := Simulator()
	if sim.ID() == "" || sim.Info.Origin != OriginCatalogue {
		t.Errorf("the simulator's library is %s, %s", sim.ID(), sim.Info.Origin)
	}
}

func TestGeneric(t *testing.T) {
	l := Generic().For(3e8)
	mean := func(id string, az int) float64 { return l.Pages[classIdx[id]][0][az].Mean }
	// The textbook values that anchor it, on average over the sides.
	avg := func(id string) float64 {
		s := 0.0
		for a := range azBins {
			s += math.Pow(10, l.Pages[classIdx[id]][0][a].Mean/10)
		}
		return 10 * math.Log10(s/azBins)
	}
	if v := avg("car"); math.Abs(v-20) > 0.5 {
		t.Errorf("a car has %.1f dBsm", v)
	}
	if v := avg("airliner"); math.Abs(v-16) > 0.5 {
		t.Errorf("an airliner has %.1f dBsm", v)
	}
	if mean("tractor_trailer", 18) < mean("car", 18)+5 || mean("container_ship", 18) < mean("fishing_boat", 18)+10 {
		t.Error("larger things are not brighter")
	}
	if mean("airliner", 18) < mean("airliner", 0)+3 {
		t.Error("an aircraft is as bright from the nose as from the side")
	}
	for _, id := range []string{"car", "container_ship", "fighter"} {
		for _, az := range []int{0, 9, 18, 30} {
			p := l.Pages[classIdx[id]][1][az]
			sum, mid, left, right := 0.0, 0.0, 0.0, 0.0
			for i, v := range p.Shape {
				sum += float64(v)
				mid += float64(v) * float64(i)
				if i < posBins/2 {
					left += float64(v)
				} else {
					right += float64(v)
				}
			}
			if math.Abs(sum-1) > 1e-4 || math.Abs(mid-(posBins-1)/2.0) > 0.6 || math.Abs(left-right) > 0.02 {
				t.Errorf("%s from %d°: a profile that sums to %.4f, with its middle at %.2f", id, 5*az, sum, mid)
			}
		}
	}
	// A ship is long from the bow and short from the side: at the ends of the
	// page from the bow, there is more.
	ship := l.Pages[classIdx["container_ship"]][0]
	if ship[0].Shape[10] < 0.01 || ship[18].Shape[10] > ship[0].Shape[10] {
		t.Errorf("profiles of a ship: %.3f from the bow, %.3f from the side", ship[0].Shape[10], ship[18].Shape[10])
	}
}

// TestStudyGeneric teaches the library from physics with looks of a truck that
// is brighter than physics says and a ship that is darker, and sees the other
// classes of their domains follow.
func TestStudyGeneric(t *testing.T) {
	g := Generic()
	s := NewStudy(g)
	at := g.For(3e8)
	truck := classIdx["box_truck"]
	for _, x := range []struct {
		class int
		off   float64
	}{{truck, 6}, {classIdx["ferry"], -6}} {
		labels := make([]float64, len(Classes))
		labels[x.class] = 1
		for i := range 200 {
			az := float64(i%36) * 5
			page := at.Pages[x.class][2][int(az/5+0.5)]
			s.See(profiled(page.Mean+x.off, az, 3e8), 0, 0.01, labels, 1)
		}
	}
	if s.Seen == 0 {
		t.Fatal("no look was taken")
	}
	o := s.Libraries()
	if o.Info.Parent != g.ID() || o.Info.Origin != OriginTaught || o.Info.Looks != s.Seen {
		t.Errorf("the taught library says %+v", o.Info)
	}
	moved := func(id string) float64 {
		c := classIdx[id]
		return o.For(3e8).Pages[c][0][9].Mean - at.Pages[c][0][9].Mean
	}
	if d := moved("box_truck"); d < 4 {
		t.Errorf("the class that was seen moved by %.1f dB", d)
	}
	if d := moved("car"); d < 2.5 || d > moved("box_truck") {
		t.Errorf("a class of its domain that was not seen moved by %.1f dB", d)
	}
	if d := moved("tanker"); d > -2.5 {
		t.Errorf("a ship that was not seen moved by %.1f dB", d)
	}
	if d := moved("airliner"); math.Abs(d) > 1 {
		t.Errorf("an aircraft moved by %.1f dB", d)
	}
	if o.For(3e8).Pages[truck][2][9].Taught == 0 {
		t.Error("a page does not know that it was taught")
	}
}

// profiled is a detection with a range profile of a few even bins.
func profiled(rcs, az, bw float64) *feed.Detection {
	d := glint(rcs, az)
	d.HRR.Bandwidth, d.HRR.BinSpacing, d.HRR.Noise = bw, 0.5, -20
	total := math.Pow(10, rcs/10)
	d.HRR.Profile = make([]float32, 40)
	for i := range d.HRR.Profile {
		v := 1e-3
		if i >= 15 && i < 25 {
			v = total / 10
		}
		d.HRR.Profile[i] = float32(10 * math.Log10(v))
	}
	return d
}
