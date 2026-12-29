// Command tracker turns measurements into tracks.
//
//	tracker feeds      the feeds of the high-fidelity simulator: reads their files in S3, writes one file per track point
//	tracker live       plain measurements from Kafka, tracks back to Kafka
//	tracker recording  the plain measurements of a recording in S3, tracks beside them
//
// Command fusion works beside it and joins its tracks with all other feeds.
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/memory"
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

func feeds(ctx context.Context, fs *flag.FlagSet) error {
	in := fs.String("in", env("FEED_IN_PREFIX", "runs/demo/in"), "prefix to read measurement files from")
	out := fs.String("out", env("FEED_OUT_PREFIX", "runs/demo/out"), "prefix to write track files to")
	use := fs.String("feeds", env("TRACKER_FEEDS", strings.Join(feedtracker.Feeds, ",")), "feeds to use, comma separated; mti alone with -features none gives a purely kinematic tracker")
	features := fs.String("features", env("TRACKER_FEATURES", feedtracker.OwnFeatures), "what to compare besides place and speed: own (size and strength), none, or state (class and size estimated for each track, see docs/fusion)")
	fs.Parse(os.Args[2:])
	store, err := openStore(ctx)
	if err != nil {
		return err
	}
	var f feedtracker.Features
	if *features == feedtracker.StateFeatures {
		f = fusion.NewTrackFeatures(fusion.Trained(), fusion.Physics())
	}
	return feedtracker.Run(ctx, store, strings.Trim(*in, "/"), strings.Trim(*out, "/"), strings.Split(*use, ","), *features, f)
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
	fmt.Fprintln(os.Stderr, "usage: tracker feeds|live|recording [flags]")
	os.Exit(2)
}

func fail(err error) {
	slog.Error("stopped", "err", err)
	os.Exit(1)
}
