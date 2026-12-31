package fusion

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

func classes(p map[string]float64) []float64 {
	o := make([]float64, len(Classes))
	left := 1.0
	for k, v := range p {
		o[classIdx[k]] = v
		left -= v
	}
	o[classIdx[Other]] += left
	return o
}

func TestSettingsDefaults(t *testing.T) {
	s := DefaultSettings()
	e := s.For(wire.Maritime, classes(map[string]float64{"tanker": 0.99}))
	if e.Level != "global" || e.Horizon != DefaultHorizon || e.Threshold != 0.5 || !e.ByAddress || e.Learned {
		t.Fatalf("defaults: %+v", e)
	}
	if s.Longest() != DefaultHorizon {
		t.Fatal(s.Longest())
	}
}

func TestSettingsLevels(t *testing.T) {
	s, err := ParseSettings([]byte(`{
		"global": {"horizon": "12h", "match_threshold": 0.5},
		"domains": {"maritime": {"horizon": "2d"}, "air": {"horizon": "1h", "confidence": 0.6}},
		"types": {"small_boats": {"match_threshold": 0.7, "confidence": 0.9}},
		"classes": {"tanker": {"horizon": "3d"}}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		dom     wire.Kind
		p       map[string]float64
		level   string
		horizon float64
		thresh  float64
	}{
		{wire.Maritime, map[string]float64{"tanker": 0.95}, "class:tanker", 3 * 86400, 0.5},
		{wire.Maritime, map[string]float64{"tanker": 0.5, "bulk_carrier": 0.45}, "domain:maritime", 2 * 86400, 0.5}, // a large ship, but large ships set nothing
		{wire.Maritime, map[string]float64{"fishing_boat": 0.6, "fast_boat": 0.35}, "type:small_boats", 2 * 86400, 0.7},
		{wire.Maritime, map[string]float64{"fishing_boat": 0.5, "fast_boat": 0.3}, "domain:maritime", 2 * 86400, 0.5}, // not sure enough of the type
		{wire.Ground, map[string]float64{"car": 0.99}, "global", 12 * 3600, 0.5},
		{wire.Air, nil, "domain:air", 3600, 0.5},
		{wire.Unknown, map[string]float64{"airliner": 0.7}, "domain:air", 3600, 0.5}, // domain from the classes, at the confidence of air
	}
	for _, c := range cases {
		var p []float64
		if c.p != nil {
			p = classes(c.p)
		}
		e := s.For(c.dom, p)
		if e.Level != c.level || e.Horizon != c.horizon || e.Threshold != c.thresh {
			t.Errorf("%v %v: got %+v, want %s %v %v", c.dom, c.p, e, c.level, c.horizon, c.thresh)
		}
	}
	if s.Longest() != 3*86400 {
		t.Error("longest", s.Longest())
	}
}

func TestSettingsLearnedYieldToPeople(t *testing.T) {
	s, err := ParseSettings([]byte(`{"domains": {"ground": {"match_threshold": 0.8}}}`))
	if err != nil {
		t.Fatal(err)
	}
	err = s.Use(map[string]Learnt{
		"global":        {Horizon: 4 * 3600, Threshold: 0.4},
		"class:car":     {Horizon: 2 * 3600, Threshold: 0.3},
		"type:warships": {Horizon: 30 * 3600},
	})
	if err != nil {
		t.Fatal(err)
	}
	car := s.For(wire.Ground, classes(map[string]float64{"car": 0.9}))
	if car.Level != "class:car" || car.Horizon != 2*3600 || car.Threshold != 0.8 || !car.Learned {
		t.Errorf("car: %+v", car) // the threshold of ground was set by hand, the horizon is learned
	}
	frigate := s.For(wire.Maritime, classes(map[string]float64{"frigate": 0.5, "patrol_boat": 0.45}))
	if frigate.Level != "type:warships" || frigate.Horizon != 30*3600 || frigate.Threshold != 0.4 {
		t.Errorf("frigate: %+v", frigate)
	}
	unsure := s.For(wire.Maritime, classes(map[string]float64{"frigate": 0.5, "tanker": 0.45}))
	if unsure.Level != "global" || unsure.Horizon != 4*3600 || unsure.Threshold != 0.4 {
		t.Errorf("unsure: %+v", unsure)
	}
	if err := s.SetHorizon(3600); err != nil {
		t.Fatal(err)
	}
	if car := s.For(wire.Ground, classes(map[string]float64{"car": 0.9})); car.Horizon != 3600 {
		t.Errorf("a horizon set by hand keeps learning out: %+v", car)
	}
	s.Learn.Off = true
	s.compile()
	if car := s.For(wire.Ground, classes(map[string]float64{"car": 0.9})); car.Level != "domain:ground" || car.Learned {
		t.Errorf("learning off: %+v", car)
	}
}

func TestSettingsErrors(t *testing.T) {
	for _, b := range []string{
		`{"global": {"horizon": "-1h"}}`,
		`{"global": {"match_threshold": 1.5}}`,
		`{"global": {"horizon": "soon"}}`,
		`{"domains": {"space": {}}}`,
		`{"classes": {"spaceship": {}}}`,
		`{"types": {"boats": {}}}`,
		`{"type_classes": {"mixed": ["car", "tanker"]}}`,
		`{"type_classes": {"a": ["car"], "b": ["car"]}}`,
		`{"global": {"horizon": "1h", "horizn": "2h"}}`,
	} {
		if _, err := ParseSettings([]byte(b)); err == nil {
			t.Errorf("%s: no error", b)
		}
	}
}

func TestDuration(t *testing.T) {
	for in, want := range map[string]float64{"90m": 5400, "12h": 43200, "2d": 172800, "1d12h": 129600, "1.5d": 129600, "45s": 45} {
		d, err := ParseDuration(in)
		if err != nil || float64(d) != want {
			t.Errorf("%s: %v %v", in, d, err)
		}
	}
	b, _ := json.Marshal(struct{ A, B, C Duration }{172800, 5400, 129600})
	if string(b) != `{"A":"2d","B":"90m","C":"36h"}` {
		t.Error(string(b))
	}
}

// The example in the repository must stay readable.
func TestSettingsExample(t *testing.T) {
	b, err := os.ReadFile("../../docs/fusion/settings.example.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := ParseSettings(b)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(s.JSON()), "horizon") {
		t.Error(string(s.JSON()))
	}
}
