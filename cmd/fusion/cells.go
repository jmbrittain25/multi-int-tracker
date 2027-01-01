package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/region"
)

// cellStudy measures what sharing the work by region costs: identity against
// the truth with one engine for each cell of a grid, overall and for entities
// that cross from one cell to another, and how the work divides.
func cellStudy(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to replay")
	hours := fs.Float64("hours", 0, "use only the first hours")
	grids := fs.String("grid", "1,2,3", "cells along each side, one grid after another")
	band := fs.Float64("band", 0.5, "degrees around a cell that its engine reads too")
	least := fs.Int("least", 2, "detections that the engines of two cells must share for their entities to be one")
	replicas := fs.Int("replicas", 4, "count the work of up to so many replicas")
	draws := fs.Int("draws", 2, "sweeps of the sampler in a round")
	out := fs.String("o", "", "file for the results as JSON")
	fs.Parse(args)
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	l, libs := fusion.Trained(), fusion.Physics()
	pts := r.Track(lab.Tracking{Mode: feedtracker.NoFeatures, Features: fusion.NewTrackFeatures(l, libs)})
	cfg := fusion.DefaultConfig()
	cfg.Draws, cfg.Trust = *draws, true
	area := r.Area()
	fmt.Fprintf(os.Stderr, "area %.2f,%.2f,%.2f,%.2f; %d files, %d track points\n", area[0], area[1], area[2], area[3], len(r.Items), len(pts))
	type result struct {
		Cells      int               `json:"cells"`
		Band       float64           `json:"band_deg"`
		Joined     lab.Identity      `json:"joined"`      // with IDs taken over from neighbours
		Apart      lab.Identity      `json:"apart"`       // each cell names its own
		Crossers   lab.Identity      `json:"crossers"`    // joined, entities in more than one cell
		Inside     lab.Identity      `json:"inside"`      // joined, entities in one cell
		CrossApart lab.Identity      `json:"cross_apart"` // apart, entities in more than one cell
		Crossing   int               `json:"crossing_entities"`
		Files      []int             `json:"files"`   // by cell
		Seconds    []float64         `json:"seconds"` // by cell
		Read       float64           `json:"read"`    // files read over all cells, per file of the recording
		Busiest    []float64         `json:"busiest"` // with 1, 2, ... replicas: seconds of the busiest one
		Owners     map[string]string `json:"owners,omitempty"`
	}
	var results []result
	for _, s := range strings.Split(*grids, ",") {
		n, err := strconv.Atoi(s)
		if err != nil {
			return err
		}
		g := region.Grid{Box: area, NX: n, NY: n, Band: *band}
		c := r.Split(g, pts)
		var res []lab.CellResult
		for k := range g.Len() {
			x := r.FuseCell(ctx, c, k, pts, cfg, l, libs)
			if ctx.Err() != nil {
				return ctx.Err()
			}
			fmt.Fprintf(os.Stderr, "%d cells: %s has %d files, %d track points, took %.0f s\n", g.Len(), g.Name(k), x.Items, x.Points, x.Seconds)
			res = append(res, x)
		}
		joined, apart := r.Join(c, res, *least), r.Join(c, res, 0)
		cross := r.Crossers(c)
		pj, pa := r.Pairs(joined), r.Pairs(apart)
		o := result{Cells: g.Len(), Band: *band, Joined: lab.ScoreIdentity(pj), Apart: lab.ScoreIdentity(pa),
			Crossers: lab.ScoreIdentity(lab.PairsOf(pj, cross, true)), Inside: lab.ScoreIdentity(lab.PairsOf(pj, cross, false)),
			CrossApart: lab.ScoreIdentity(lab.PairsOf(pa, cross, true)), Crossing: len(cross)}
		total := 0
		for _, x := range res {
			o.Files = append(o.Files, x.Items)
			o.Seconds = append(o.Seconds, x.Seconds)
			total += x.Items
		}
		o.Read = float64(total) / float64(len(r.Items))
		var names []string
		for k := range g.Len() {
			names = append(names, g.Name(k))
		}
		for k := 1; k <= *replicas; k++ {
			var rs []string
			for i := range k {
				rs = append(rs, fmt.Sprintf("fusion-%d", i))
			}
			own := region.Assign(names, rs)
			busy := map[string]float64{}
			for i, nm := range names {
				busy[own[nm]] += res[i].Seconds
			}
			most := 0.0
			for _, v := range busy {
				most = max(most, v)
			}
			o.Busiest = append(o.Busiest, most)
		}
		fmt.Printf("%d cells, band %.2f°: joined %v\n", o.Cells, *band, o.Joined)
		fmt.Printf("    apart    %v\n", o.Apart)
		fmt.Printf("    %d crossing entities: joined %v\n", o.Crossing, o.Crossers)
		fmt.Printf("    crossing, apart        %v\n", o.CrossApart)
		fmt.Printf("    inside one cell        %v\n", o.Inside)
		fmt.Printf("    files read %.2f times; busiest replica of 1..%d: %v s\n", o.Read, *replicas, o.Busiest)
		results = append(results, o)
	}
	if *out == "" {
		return nil
	}
	b, err := json.MarshalIndent(results, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}
