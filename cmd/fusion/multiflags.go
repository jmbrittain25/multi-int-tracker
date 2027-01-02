package main

import (
	"flag"
	"maps"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	// Readers of many looks register themselves by name (multi.Register).
	_ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi/multitest"
)

// multiFlags choose a reader of many looks and, if wanted, its weights.
type multiFlags struct {
	name               *string
	class, same, noise *float64
}

func (m *multiFlags) flags(fs *flag.FlagSet, cfg *fusion.Config) {
	m.name = fs.String("multilook", env("FUSION_MULTILOOK", "off"), "read the radar looks of each piece together with this extractor (see internal/hrr/multi), or off")
	m.class = fs.Float64("multilook-class", -1, "share of the class and size evidence that the set gives, if not the learned one")
	m.same = fs.Float64("multilook-same", -1, "weight of the set's word on joins, if not the learned one; 0 for none")
	m.noise = fs.Float64("multilook-noise", -1, "share of the log odds of a false alarm that the set gives, if not the learned one")
}

// apply checks the name and puts weights that were given into the learned
// numbers, where the engine takes them from and where they are summed up for a
// restart.
func (m *multiFlags) apply(cfg *fusion.Config, l *fusion.Learned) error {
	if err := fusion.CheckMultiLook(*m.name); err != nil {
		return err
	}
	cfg.MultiLook = *m.name
	if *m.name == "off" || *m.name == "" {
		cfg.MultiLook = ""
		return nil
	}
	w := l.WeightsFor(*m.name)
	for _, x := range []struct {
		v  float64
		to *float64
	}{{*m.class, &w.Class}, {*m.same, &w.Same}, {*m.noise, &w.Noise}} {
		if x.v >= 0 {
			*x.to = x.v
		}
	}
	if w != l.WeightsFor(*m.name) {
		l.Multi = maps.Clone(l.Multi)
		if l.Multi == nil {
			l.Multi = map[string]fusion.MultiWeights{}
		}
		l.Multi[*m.name] = w
	}
	return nil
}
