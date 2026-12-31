// Command fusion runs the feature-aided fusion layer and its laboratory.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"runtime/pprof"
	"syscall"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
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
		in := fs.String("i", "-", "labelled looks to learn from, as sim looks writes them; - is standard input")
		out := fs.String("o", "internal/fusion/physics.gob.zst", "file to write")
		wrong := fs.Float64("wrong", 0, "spoil the library that comes with the program by so many decibels instead, to test with")
		fs.Parse(os.Args[2:])
		var l fusion.Libraries
		if *wrong > 0 {
			l = fusion.Physics().Wrong(*wrong, 1)
		} else {
			from := os.Stdin
			if *in != "-" {
				if from, err = os.Open(*in); err != nil {
					break
				}
			}
			l, err = fusion.BuildLibraries(bufio.NewReaderSize(from, 1<<20))
		}
		if err == nil {
			var b []byte
			if b, err = l.Encode(); err == nil {
				err = os.WriteFile(*out, b, 0o644)
			}
		}
	case "run":
		err = liveRun(ctx, fs, os.Args[2:])
	case "learn":
		err = learn(ctx, fs, os.Args[2:])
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
	fmt.Fprintln(os.Stderr, "usage: fusion run|record|library|learn|eval|gate|revisit|checkpoints|cells [flags]")
	os.Exit(2)
}
