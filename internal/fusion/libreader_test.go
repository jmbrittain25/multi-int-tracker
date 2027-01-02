package fusion

import (
	"math"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

func TestLibraryReader(t *testing.T) {
	x, ok := multi.Lookup("library")
	if !ok {
		t.Fatal("no library reader registered")
	}
	r := x.(*LibraryReader)
	d := profiled(20, 30, 3e8)
	l := multi.FromDetection(d, 0, 5)

	// One look is what the library says of it alone.
	got := r.Evidence([]multi.Look{l})
	p := Prepare(d, 0, 5*geo.Deg)
	want := r.Libs.For(d.HRR.Bandwidth).Evidence(&p, r.Tune.HRRTrust)
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			t.Fatalf("cell %d: %g, the library alone says %g", i, got[i], want[i])
		}
	}

	s := r.Summarize([]multi.Look{l, l})
	if len(s.ClassLL) != len(multi.Classes()) {
		t.Fatalf("%d class likelihoods for %d classes", len(s.ClassLL), len(multi.Classes()))
	}
	if !(s.Length > 0) || !(s.Width > 0) || s.N != 2 {
		t.Errorf("summary %+v", s)
	}
	// Two summaries alike are more likely one class than two.
	if v := r.Same(&s, &s); !(v >= 0) {
		t.Errorf("Same of one summary with itself is %g", v)
	}
	if e := r.Summarize(nil); e.ClassLL != nil {
		t.Errorf("no looks gave class evidence")
	}
}
