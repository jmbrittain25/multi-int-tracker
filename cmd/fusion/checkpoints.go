package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"runtime"
	"slices"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
)

// checkpointStudy replays a recording with the settings of the service and
// measures, every so many rounds, what a checkpoint costs: its size, the time
// to write it and to read it back, against the time that a replay from the
// start takes to come that far.
func checkpointStudy(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to replay")
	hours := fs.Float64("hours", 0, "use only the first hours")
	every := fs.Int("every", 12, "rounds between two checkpoints")
	out := fs.String("o", "", "file for the results as JSON")
	draws := fs.Int("draws", 6, "sweeps of the sampler in a round, as in the service")
	scratch := fs.String("scratch", "checkpoint.snap", "file to write checkpoints to and read them from")
	fs.Parse(args)
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	l, libs := fusion.Trained(), fusion.Physics()
	pts := r.Track(lab.Tracking{Mode: feedtracker.NoFeatures, Features: fusion.NewTrackFeatures(l, libs)})
	cfg := fusion.DefaultConfig()
	cfg.Draws, cfg.Trust, cfg.Count = *draws, true, true
	rounds := 0
	cfg.Told = func() { rounds++ }
	e := fusion.NewEngine(cfg, l, libs)
	type sample struct {
		Hours     float64  `json:"hours"`
		Round     int      `json:"round"`
		Replay    float64  `json:"replay_s"` // fusing from the start to here, without the checkpoints
		Write     float64  `json:"write_s"`
		Read      float64  `json:"read_s"`
		Bytes     int      `json:"bytes"`
		Raw       int64    `json:"raw_bytes"`
		Objects   int      `json:"objects"`
		Nodes     int      `json:"nodes"`
		Entities  int      `json:"entities"`
		HeapBytes uint64   `json:"heap_bytes"`
		Top       []string `json:"top,omitempty"`
	}
	var samples []sample
	var spent time.Duration // on checkpoints, not on fusing
	began := time.Now()
	at, last := lab.Position{}, 0
	for {
		var done bool
		at, done = r.FuseFrom(ctx, e, pts, at, func() bool { return rounds-last >= *every })
		if done || ctx.Err() != nil {
			break
		}
		last = rounds
		// Written to a file and read back into a new engine, which goes on in
		// place of the old one: the rest of the replay checks the checkpoint.
		t0 := time.Now()
		f, err := os.Create(*scratch)
		if err != nil {
			return err
		}
		w := bufio.NewWriterSize(f, 1<<20)
		st, err := e.Snapshot(w)
		if err == nil {
			err = w.Flush()
		}
		if err := errors.Join(err, f.Close()); err != nil {
			return err
		}
		t1 := time.Now()
		info, err := os.Stat(*scratch)
		if err != nil {
			return err
		}
		size := int(info.Size())
		e = nil
		runtime.GC()
		f, err = os.Open(*scratch)
		if err != nil {
			return err
		}
		e, _, err = fusion.Restore(bufio.NewReaderSize(f, 1<<20), cfg, l, libs)
		f.Close()
		if err != nil {
			return err
		}
		t2 := time.Now()
		var ms runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&ms)
		s := sample{Hours: (e.Graph.Now - float64(r.Start.Unix())) / 3600, Round: rounds, Replay: (t0.Sub(began) - spent).Seconds(),
			Write: t1.Sub(t0).Seconds(), Read: t2.Sub(t1).Seconds(), Bytes: size, Raw: st.Raw, Objects: st.Objects,
			Nodes: len(e.Graph.Nodes), Entities: len(e.Graph.Entities), HeapBytes: ms.HeapAlloc}
		if rounds%(4**every) == 0 {
			sizes, err := e.SnapshotSizes()
			if err != nil {
				return err
			}
			names := slices.SortedFunc(maps.Keys(sizes), func(a, b string) int { return int(sizes[b][1] - sizes[a][1]) })
			for _, n := range names[:min(6, len(names))] {
				s.Top = append(s.Top, fmt.Sprintf("%s: %d objects, %.1f MB", n, sizes[n][0], float64(sizes[n][1])/1e6))
			}
		}
		spent += time.Since(t0)
		samples = append(samples, s)
		fmt.Fprintf(os.Stderr, "hour %.1f, round %d: %.1f MB (%.1f MB raw, %d objects) written in %.2f s, read in %.2f s; replay to here %.0f s; heap %.0f MB\n",
			s.Hours, s.Round, float64(s.Bytes)/1e6, float64(s.Raw)/1e6, s.Objects, s.Write, s.Read, s.Replay, float64(s.HeapBytes)/1e6)
		for _, t := range s.Top {
			fmt.Fprintln(os.Stderr, "   ", t)
		}
	}
	if *out == "" {
		return ctx.Err()
	}
	b, err := json.MarshalIndent(samples, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}
