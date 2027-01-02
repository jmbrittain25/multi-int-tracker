package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// looks writes the radar detections of a recording, with their truth and the
// tracks that took them, as arrays for Python (numpy .npz).
func looks(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to read")
	out := fs.String("o", "looks.npz", "file to write")
	hours := fs.Float64("hours", 0, "use only the first hours; 0: all")
	kind := fs.String("tracker", lab.MHT, "tracker whose tracks to name: mht, gnn or none")
	var multi mht.Config
	multi.Flags(fs, "mht-")
	fs.Parse(args)
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	var pts []feedtracker.Point
	if *kind != "none" {
		began := time.Now()
		pts = r.Track(lab.Tracking{Kind: *kind, MHT: multi, Mode: feedtracker.NoFeatures})
		fmt.Printf("%s: %d points in %.0f s\n", *kind, len(pts), time.Since(began).Seconds())
	}
	return r.Looks(pts).Save(*out)
}
