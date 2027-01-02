package main

import (
	"context"
	"flag"
	"fmt"
	"maps"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
	// Readers of many looks register themselves by name (multi.Register).
	_ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi/multitest"
	_ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/setnet"
)

// multiFlags choose a reader of many looks and, if wanted, its weights.
type multiFlags struct {
	name               *string
	class, same, noise *float64
	entities           *bool
}

func (m *multiFlags) flags(fs *flag.FlagSet) {
	m.name = fs.String("multilook", env("FUSION_MULTILOOK", "off"), "read the radar looks of each piece together with this extractor (see internal/hrr/multi), or off")
	m.class = fs.Float64("multilook-class", -1, "share of the class and size evidence that the set gives, if not the learned one")
	m.same = fs.Float64("multilook-same", -1, "weight of the set's word on joins, if not the learned one; 0 for none")
	m.noise = fs.Float64("multilook-noise", -1, "share of the log odds of a false alarm that the set gives, if not the learned one")
	m.entities = fs.Bool("multilook-entities", true, "read the kept looks of whole entities together too, not only those of pieces")
}

// apply checks the name and puts weights that were given into the learned
// numbers, where the engine takes them from and where they are summed up for a
// restart.
func (m *multiFlags) apply(cfg *fusion.Config, l *fusion.Learned) error {
	if err := fusion.CheckMultiLook(*m.name); err != nil {
		return err
	}
	cfg.MultiLook, cfg.PiecesOnly = *m.name, !*m.entities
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

// learnMulti fits the weights of a reader of many looks on one recording (seed 3
// in the reports; never the one it is tested on) and writes the learned numbers
// with them.
func learnMulti(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to learn from")
	hours := fs.Float64("hours", 0, "use only the first hours")
	out := fs.String("o", "learned-multi.json", "file to write: the learned numbers, with the weights of the extractor")
	model := fs.String("learned", "", "learned numbers to start from, instead of those that come with the program")
	kind := fs.String("tracker-kind", lab.MHT, "the tracker that the fusion runs behind: gnn or mht")
	var tracking mht.Config
	tracking.Flags(fs, "mht-")
	library := fs.String("library", "default", "library to use: a file, or one that comes with the program")
	var mw multiFlags
	cfg := fusion.DefaultConfig()
	mw.flags(fs)
	fs.Parse(args)
	l := fusion.Trained()
	if *model != "" {
		var err error
		if l, err = fusion.ReadLearned(*model); err != nil {
			return err
		}
	}
	if err := mw.apply(&cfg, l); err != nil {
		return err
	}
	if cfg.MultiLook == "" {
		return fmt.Errorf("learn-multi needs -multilook")
	}
	libs, err := loadLibrary(*library)
	if err != nil {
		return err
	}
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	began := time.Now()
	pts := r.Track(lab.Tracking{Kind: *kind, MHT: tracking, Mode: feedtracker.NoFeatures})
	fmt.Printf("%s: %d points in %.0f s\n", *kind, len(pts), time.Since(began).Seconds())
	cfg.OnlyPieces = true // pieces and their evidence, without matching
	e := fusion.NewEngine(cfg, l, libs)
	r.Fuse(ctx, e, pts, nil)
	if ctx.Err() != nil {
		return ctx.Err()
	}
	noise := map[string]bool{}
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil && len(r.Items[i].Entities) == 0 {
			noise[d.ID] = true
		}
	}
	w, err := fusion.FitMulti(l, cfg.MultiLook, [][]fusion.Labelled{r.Label(e)}, func(id string) bool { return noise[id] },
		func(f string, a ...any) { fmt.Printf(f+"\n", a...) })
	if err != nil {
		return err
	}
	c := e.MultiCost()
	fmt.Printf("%s: weights %+v; %d sets of %.1f looks read in %.1f s\n", cfg.MultiLook, w, c.Sets, c.Looks, c.Seconds)
	l.Multi = maps.Clone(l.Multi)
	if l.Multi == nil {
		l.Multi = map[string]fusion.MultiWeights{}
	}
	l.Multi[cfg.MultiLook] = w
	l.Note += fmt.Sprintf("; weights of %s fitted on %s", cfg.MultiLook, *in)
	return save(l, *out)
}
