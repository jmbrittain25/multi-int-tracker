package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// revisit scores the tracker alone on a run of the simulator with a radar that
// looks at its region every so often.
func revisit(ctx context.Context, fs *flag.FlagSet, args []string) error {
	run := fs.String("run", env("RUN_PREFIX", "runs/demo"), "prefix of a finished run of the simulator in the bucket")
	every := fs.Duration("every", time.Minute, "how often the radar of the run looks at a place")
	region := fs.String("region", "", "where to score: west,south,east,north")
	hold := fs.Duration("hold", 0, "a track holds an entity while its latest point is no older; 0 means three looks, at least 30 s")
	out := fs.String("o", "", "file for the result as JSON")
	fs.Parse(args)
	var area lab.Area
	if _, err := fmt.Sscanf(*region, "%f,%f,%f,%f", &area[0], &area[1], &area[2], &area[3]); err != nil {
		return fmt.Errorf("region %q: %w", *region, err)
	}
	if *hold == 0 {
		*hold = max(3**every, 30*time.Second)
	}
	store, err := objstore.Open(objstore.FromEnv())
	if err != nil {
		return err
	}
	r, err := lab.FromRun(ctx, store, *run, nil)
	if err != nil {
		return err
	}
	keep := map[string]bool{}
	for _, e := range r.Owner() {
		keep[e] = true
	}
	truth, err := lab.FineTruth(ctx, store, *run, keep)
	if err != nil {
		return err
	}
	// A point for every look, so that what the tracker knew is what is scored.
	pts := r.Track(lab.Tracking{Mode: feedtracker.NoFeatures, Features: fusion.NewTrackFeatures(fusion.Trained(), fusion.Physics()), PointEvery: -1})
	c := r.Held(pts, truth, area, every.Seconds(), hold.Seconds())
	fmt.Printf("every %v: %d detections, %d points, %d tracks, %.1f false tracks an hour, %.3f of detections mixed in\n", *every, c.Detections, c.Points, c.Tracks, c.False, c.Mixed)
	for _, d := range c.Domains {
		fmt.Printf("  %-9s %4d entities %7.0f min  held %.3f  near %.3f  median %6.0f m  p90 %6.0f m  velocity %.2f m/s  tracks %.2f  breaks %.2f/h (%.2f back)  swaps %.2f/h  first after %.0f s  never %d\n",
			d.Domain, d.Entities, d.Minutes, d.Covered, d.Near, d.Median, d.P90, d.Velocity, d.Tracks, d.Breaks, d.Flips, d.Swaps, d.First, d.Never)
	}
	if *out != "" {
		b, err := json.MarshalIndent(c, "", " ")
		if err != nil {
			return err
		}
		return os.WriteFile(*out, b, 0o644)
	}
	return nil
}
