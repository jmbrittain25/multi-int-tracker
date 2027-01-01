package fusion

import "testing"

// TestStudyKept keeps a study, adds it to another, and gets the same library.
func TestStudyKept(t *testing.T) {
	g := Generic()
	s := NewStudy(g)
	labels := make([]float64, len(Classes))
	labels[classIdx["tanker"]], labels[classIdx["ferry"]] = 0.7, 0.3
	for i := range 50 {
		s.See(profiled(40+float64(i%5), float64(i*7%180), 3e8), 0, 0.01, labels, 0.5)
		s.See(profiled(35, float64(i*11%180), 6e8), 0, 0.01, labels, 0.5)
	}
	b, err := s.Encode()
	if err != nil {
		t.Fatal(err)
	}
	k := NewStudy(g)
	if err := k.Add(b); err != nil {
		t.Fatal(err)
	}
	if k.Seen != s.Seen || k.Libraries().ID() != s.Libraries().ID() {
		t.Errorf("a kept study of %.0f looks taught %s, the first one %s", k.Seen, k.Libraries().ID(), s.Libraries().ID())
	}
	// Two halves are as good as the whole.
	if err := k.Add(b); err != nil {
		t.Fatal(err)
	}
	if k.Seen != 2*s.Seen {
		t.Errorf("%.0f looks after adding twice %.0f", k.Seen, s.Seen)
	}
	if err := k.Add([]byte("nothing")); err == nil {
		t.Error("took a study from nothing")
	}
}
