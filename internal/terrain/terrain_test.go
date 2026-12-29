package terrain

import "testing"

func TestIsWater(t *testing.T) {
	for _, c := range []struct {
		name     string
		lon, lat float64
		water    bool
	}{
		{"open sea", 30, 34, true}, {"Mount Olympus", 22.352, 40.085, false}, {"Ankara", 32.85, 39.93, false},
		{"Suez Canal at Ismailia", 32.3420, 30.70, true}, {"Nile Delta", 31.0, 30.8, false}, {"outside the region", 0, 45, false},
	} {
		if IsWater(c.lon, c.lat) != c.water {
			t.Errorf("%s: water %v", c.name, !c.water)
		}
	}
}
