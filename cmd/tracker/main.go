// Command tracker turns measurements into tracks.
//
//	tracker feeds      the feeds of the high-fidelity simulator: reads their files in S3, writes one file per track point
//	tracker replay     the same in memory, from a recording of fusion record: track points as JSON lines
//	tracker live       plain measurements from Kafka, tracks back to Kafka
//	tracker recording  the plain measurements of a recording in S3, tracks beside them
//
// Command fusion works beside it and joins its tracks with all other feeds.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/memory"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/tracker"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	memory.Respect()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	var err error
	switch os.Args[1] {
	case "feeds":
		err = feeds(ctx, fs)
	case "replay":
		err = replay(ctx, fs)
	case "live":
		brokers := fs.String("brokers", env("KAFKA_BROKERS", "localhost:19092"), "Kafka brokers, comma separated")
		cfg := settings(fs)
		err = tracker.Live(ctx, cfg, strings.Split(*brokers, ","))
	case "recording":
		prefix := fs.String("prefix", "scenarios/demo", "the recording in the bucket")
		cfg := settings(fs)
		var store *objstore.Store
		if store, err = openStore(ctx); err == nil {
			err = tracker.Recording(ctx, cfg, store, strings.Trim(*prefix, "/"))
		}
	default:
		usage()
	}
	if err != nil && ctx.Err() == nil {
		fail(err)
	}
}

// choice is the tracker that the flags ask for.
type choice struct {
	kind, feeds, features *string
	mht                   mht.Config
}

func choose(fs *flag.FlagSet) *choice {
	c := &choice{}
	c.kind = fs.String("tracker", env("TRACKER_KIND", "mht"), "mht: multiple hypotheses, radar only, kinematic (docs/tracker); gnn: the old tracker, global nearest neighbour, all feeds")
	c.feeds = fs.String("feeds", os.Getenv("TRACKER_FEEDS"), "feeds to use, comma separated (gnn only; the default is all it reads); mti alone with -features none gives a purely kinematic tracker")
	c.features = fs.String("features", os.Getenv("TRACKER_FEATURES"), "what to compare besides place and speed: own (size and strength, the default of gnn), none (the default of mht), or state (class and size estimated for each track, see docs/fusion)")
	c.mht.Flags(fs, "mht-")
	return c
}

// engine checks the choice and gives the feeds, what tracker.json says of the
// tracker, and how to make one.
func (c *choice) engine() (feeds []string, said string, newEngine func() feedtracker.Engine, err error) {
	var f feedtracker.Features
	switch *c.kind {
	case "mht":
		if *c.feeds != "" && *c.feeds != feed.MTI {
			return nil, "", nil, fmt.Errorf("the MHT reads %s only, not %s", feed.MTI, *c.feeds)
		}
		cfg := c.mht
		switch *c.features {
		case "", feedtracker.NoFeatures:
		case feedtracker.StateFeatures:
			cfg.Features = fusion.NewTrackFeatures(fusion.Trained(), fusion.Physics())
		default:
			return nil, "", nil, fmt.Errorf("the MHT uses features %q not; it knows none and state", *c.features)
		}
		if _, err := mht.New(cfg); err != nil {
			return nil, "", nil, err
		}
		return []string{feed.MTI}, cfg.String(), func() feedtracker.Engine {
			tr, _ := mht.New(cfg)
			return tr
		}, nil
	case "gnn":
		feeds = feedtracker.Feeds
		if *c.feeds != "" {
			feeds = strings.Split(*c.feeds, ",")
		}
		mode := *c.features
		if mode == "" {
			mode = feedtracker.OwnFeatures
		}
		if mode == feedtracker.StateFeatures {
			f = fusion.NewTrackFeatures(fusion.Trained(), fusion.Physics())
		}
		said := mode
		if mode == feedtracker.OwnFeatures {
			said = ""
		}
		return feeds, said, func() feedtracker.Engine {
			tr := feedtracker.NewTracker()
			tr.Use(mode, f)
			return tr
		}, nil
	}
	return nil, "", nil, fmt.Errorf("there is no tracker called %q: mht or gnn", *c.kind)
}

func feeds(ctx context.Context, fs *flag.FlagSet) error {
	in := fs.String("in", env("FEED_IN_PREFIX", "runs/demo/in"), "prefix to read measurement files from")
	out := fs.String("out", env("FEED_OUT_PREFIX", "runs/demo/out"), "prefix to write track files to")
	c := choose(fs)
	fs.Parse(os.Args[2:])
	if *c.kind == "gnn" {
		// As before, so that its tracks on S3 go on after a restart.
		feeds, _, _, err := c.engine()
		if err != nil {
			return err
		}
		store, err := openStore(ctx)
		if err != nil {
			return err
		}
		mode := *c.features
		if mode == "" {
			mode = feedtracker.OwnFeatures
		}
		var f feedtracker.Features
		if mode == feedtracker.StateFeatures {
			f = fusion.NewTrackFeatures(fusion.Trained(), fusion.Physics())
		}
		return feedtracker.Run(ctx, store, strings.Trim(*in, "/"), strings.Trim(*out, "/"), feeds, mode, f)
	}
	feeds, said, newEngine, err := c.engine()
	if err != nil {
		return err
	}
	store, err := openStore(ctx)
	if err != nil {
		return err
	}
	return feedtracker.RunWith(ctx, store, strings.Trim(*in, "/"), strings.Trim(*out, "/"), feeds, said, newEngine)
}

// replay tracks a recording in memory, as tracker feeds would track its files.
func replay(ctx context.Context, fs *flag.FlagSet) error {
	in := fs.String("i", "recording.gob.zst", "recording of fusion record")
	hours := fs.Float64("hours", 0, "use only the first hours")
	out := fs.String("o", "points.jsonl", "file for the track points, one JSON a line in order of issue")
	stats := fs.String("stats", "", "file for what the tracker counted, as JSON")
	c := choose(fs)
	fs.Parse(os.Args[2:])
	feeds, said, newEngine, err := c.engine()
	if err != nil {
		return err
	}
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	tr := newEngine()
	files, points := 0, 0
	var heap uint64
	var ms runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&ms)
	loaded := ms.HeapAlloc // the recording
	write := func(ps []feedtracker.Point) error {
		for i := range ps {
			b, err := json.Marshal(&ps[i].TrackPoint)
			if err != nil {
				return err
			}
			w.Write(b)
			w.WriteByte('\n')
		}
		points += len(ps)
		return nil
	}
	var used syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &used)
	cpu0 := time.Duration(used.Utime.Nano() + used.Stime.Nano())
	began := time.Now()
	for i := range r.Items {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		it := &r.Items[i]
		if !slices.Contains(feeds, it.Header().Feed) {
			continue
		}
		files++
		if err := write(tr.Add(it.Value())); err != nil {
			return err
		}
		if files%20000 == 0 {
			runtime.GC()
			runtime.ReadMemStats(&ms)
			heap = max(heap, ms.HeapAlloc)
			slog.Info("replaying", "files", files, "points", points, "simulated", time.UnixMilli(int64(tr.Clock()*1000)).UTC().Format(time.RFC3339), "heap_mb", (ms.HeapAlloc-min(ms.HeapAlloc, loaded))/1e6)
		}
	}
	if err := write(tr.Finish()); err != nil {
		return err
	}
	syscall.Getrusage(syscall.RUSAGE_SELF, &used)
	cpu := time.Duration(used.Utime.Nano()+used.Stime.Nano()) - cpu0
	runtime.GC()
	runtime.ReadMemStats(&ms)
	heap = max(heap, ms.HeapAlloc)
	fmt.Printf("%s: %d files, %d points, %.1f s wall, %.1f s CPU, %.1f µs CPU a file, tracker's heap at most %.0f MB (sampled after collection every 20,000 files, less the recording)\n",
		said, files, points, time.Since(began).Seconds(), cpu.Seconds(), float64(cpu.Microseconds())/float64(max(files, 1)), float64(heap-min(heap, loaded))/1e6)
	if *stats != "" {
		var v any = map[string]any{"tracker": said}
		if m, ok := tr.(*mht.Tracker); ok {
			v = map[string]any{"tracker": said, "stats": m.Stats}
		}
		b, err := json.Marshal(v)
		if err != nil {
			return err
		}
		if err := os.WriteFile(*stats, b, 0o644); err != nil {
			return err
		}
	}
	return w.Flush()
}

// settings parses the flags too.
func settings(fs *flag.FlagSet) tracker.Config {
	path := fs.String("config", os.Getenv("TRACKER_CONFIG"), "YAML settings; anything missing keeps its default")
	fs.Parse(os.Args[2:])
	c, err := tracker.Load(*path)
	if err != nil {
		fail(err)
	}
	return c
}

func openStore(ctx context.Context) (*objstore.Store, error) {
	s, err := objstore.Open(objstore.FromEnv())
	if err != nil {
		return nil, err
	}
	return s, s.EnsureBucket(ctx)
}

func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: tracker feeds|replay|live|recording [flags]")
	os.Exit(2)
}

func fail(err error) {
	slog.Error("stopped", "err", err)
	os.Exit(1)
}
