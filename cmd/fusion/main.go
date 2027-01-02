// Command fusion runs the feature-aided fusion layer and its laboratory.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"runtime/pprof"
	"syscall"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if path := os.Getenv("FUSION_PROFILE"); path != "" { // for go tool pprof
		if f, err := os.Create(path); err == nil && pprof.StartCPUProfile(f) == nil {
			fmt.Fprintln(os.Stderr, "profiling into", path)
		}
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	var err error
	switch os.Args[1] {
	case "record":
		name := fs.String("run", env("RUN_PREFIX", "runs/demo"), "prefix of a finished run of the simulator in the bucket")
		out := fs.String("o", "recording.gob.zst", "file to write")
		fs.Parse(os.Args[2:])
		var store *objstore.Store
		if store, err = objstore.Open(objstore.FromEnv()); err == nil {
			var rec *lab.Recording
			rec, err = lab.FromRun(ctx, store, *name, func(read, of int) { fmt.Fprintf(os.Stderr, "%d of %d files\n", read, of) })
			if err == nil {
				err = rec.Save(*out)
			}
		}
	case "library":
		err = library(fs, os.Args[2:])
	case "run":
		err = liveRun(ctx, fs, os.Args[2:])
	case "learn":
		err = learn(ctx, fs, os.Args[2:])
	case "learn-multi":
		err = learnMulti(ctx, fs, os.Args[2:])
	case "gate":
		err = gate(fs, os.Args[2:])
	case "revisit":
		err = revisit(ctx, fs, os.Args[2:])
	case "eval":
		err = eval(ctx, fs, os.Args[2:])
	case "checkpoints":
		err = checkpointStudy(ctx, fs, os.Args[2:])
	case "cells":
		err = cellStudy(ctx, fs, os.Args[2:])
	case "looks":
		err = looks(fs, os.Args[2:])
	case "multilook":
		err = multilook(fs, os.Args[2:])
	case "trade":
		err = trade(ctx, fs, os.Args[2:])
	case "hotpath":
		err = hotpath(fs, os.Args[2:])
	case "hrr-dump":
		err = hrrDump(fs, os.Args[2:])
	case "rcs":
		err = rcsLooks(fs, os.Args[2:])
	default:
		usage()
	}
	pprof.StopCPUProfile()
	if err != nil {
		fmt.Fprintln(os.Stderr, "fusion:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: fusion run|record|library|learn|learn-multi|eval|trade|looks|multilook|hotpath|rcs|gate|revisit|checkpoints|cells|hrr-dump [flags]")
	os.Exit(2)
}
