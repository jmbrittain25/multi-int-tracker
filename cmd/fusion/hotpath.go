package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	noisegate "github.com/jmbrittain25/multi-int-tracker/internal/gate"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// hotpath runs the MHT alone behind a gate for noise, and measures quality,
// load, CPU time and latency (docs/hotpath/NOISE.md).
func hotpath(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to replay")
	hours := fs.Float64("hours", 2, "use only the first hours")
	name := fs.String("name", "", "label of the result")
	out := fs.String("o", "", "file for the results as JSON")
	scorer := fs.String("gate", "none", "what judges noise: none, "+strings.Join(lab.GateScorers, ", "))
	policy := fs.String("policy", noisegate.Drop, "what the gate does: "+strings.Join(noisegate.Policies, ", "))
	threshold := fs.Float64("threshold", 0, "drop what is more likely noise than this (drop: 0.5, hybrid: 0.99, oracle: what it flags)")
	prior := fs.Float64("prior", 0, "share of noise the scorer was fitted on, for the soft ratio; 0: the scorer's own")
	most := fs.Float64("most", 10, "largest soft ratio either way, in nats")
	here := fs.Float64("here", 0, "share of noise where the gate runs: if set, the threshold is a probability of noise at this share, not at the scorer's prior")
	clutter := fs.String("clutter", "fixed", "density of false alarms for the MHT: fixed (as measured on base), learn (learned as it runs, for each mode), map (learned, and for each cell of a kilometre), xK (K times the measured), or learn,xK (learned, from K times)")
	features := fs.String("features", "none", "features in the MHT's state: "+strings.Join(slices.Sorted(maps.Keys(lab.HotFeatures)), ", "))
	inject := fs.Float64("inject", 0, "add copies of real noise until there are this many noise detections for each true one (0: none)")
	seed := fs.Uint64("seed", 1, "seed of the injected noise and of the oracle")
	catch := fs.Float64("catch", 0.99, "oracle: share of noise that it calls noise")
	lose := fs.Float64("lose", 0.01, "oracle: share of true detections that it calls noise")
	train := fs.String("train", "", "recording to fit a learned scorer on (snr, logistic); empty: the one replayed (hours after -train-from)")
	trainFrom := fs.Float64("train-from", 0, "hours into the training recording to start at")
	trainHours := fs.Float64("train-hours", 2, "hours of the training recording to fit on")
	budget := fs.Duration("budget", 0, "stop the replay after this long on the wall clock (0: never)")
	keepTrue := fs.Float64("keep-true", 0, "set the threshold so that this share of the true detections of the training recording pass (drop and hybrid; 0: -threshold)")
	var multi mht.Config
	multi.Flags(fs, "mht-")
	fs.Parse(args)
	if err := parseClutter(*clutter, &multi); err != nil {
		return err
	}
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	var inj *lab.Injected
	if *inject > 0 {
		var x lab.Injected
		r, x = r.Inject(*inject, *seed)
		inj = &x
		fmt.Fprintf(os.Stderr, "injected %d noise detections: %d true, %d noise\n", x.Added, x.True, x.After)
	}
	h := lab.HotPath{Name: *name, MHT: multi, Features: *features, Budget: *budget}
	var model any
	if *scorer != "none" {
		tr := r
		if slices.Contains(lab.Fitted, *scorer) || *keepTrue > 0 && *scorer != "oracle" {
			if tr, err = trainingSet(*train, *in, *trainFrom, *trainHours); err != nil {
				return err
			}
			if *inject > 0 {
				tr, _ = tr.Inject(*inject, *seed+1)
			}
		}
		s, m, err := lab.NewScorer(*scorer, r, tr, lab.OracleSpec{Catch: *catch, Lose: *lose, Seed: *seed})
		if err != nil {
			return err
		}
		model = m
		h.Gate = &noisegate.Gate{Scorer: s, Policy: *policy, Threshold: *threshold, Prior: *prior, Most: *most, Here: *here}
		if *keepTrue > 0 && *scorer != "oracle" {
			h.Gate.Threshold = lab.KeepTrue(s, tr, *keepTrue)
			fmt.Fprintf(os.Stderr, "threshold %g lets %g of the true detections of the training set pass\n", h.Gate.Threshold, *keepTrue)
		}
	}
	res, err := r.HotPath(h)
	if err != nil {
		return err
	}
	res.Inject = inj
	q := res.Quality
	fmt.Printf("%-28s %s  gate %s; %d true, %d noise; dropped %d true, kept %d noise (AUC %.3f)\n", *name, res.MHT, res.Gate, res.True, res.Noise, res.TrueLost, res.NoiseKept, res.AUC)
	fmt.Printf("  quality  %v\n  tracked %.3f of entities each window; %d tracks, %d of noise (%.0f track-hours); noise named %d, held %d; swaps %.1f, breaks %.1f per 1000\n",
		q.Identity, q.Tracked, q.Tracks, q.NoiseTracks, q.NoiseTrackSeconds/3600, q.NoiseNamed, q.NoiseHeld, q.Changes.Per1000[0], q.Changes.Per1000[1])
	l := res.Load
	fmt.Printf("  load     %d trees, %d problems, %d assignments, %d decided at once; most %d leaves, %d clusters, %d hypotheses, largest %d trees\n",
		l.Trees, l.Problems, l.Assignments, l.Decided, l.Most.Leaves, l.Most.Clusters, l.Most.Hypotheses, l.Largest)
	c := res.CPU
	fmt.Printf("  cpu      gate %.1f µs (p99 %.1f), tracker %.1f µs (p50 %.1f, p99 %.0f), %.1f µs for each detection\n", c.Gate.Mean, c.Gate.P99, c.Tracker.Mean, c.Tracker.P50, c.Tracker.P99, c.PerDetection)
	w := res.Queue
	fmt.Printf("  queue    wait p99 %.3f s, max %.2f s; busy at most %.1f s, keeps up %v; load %.4f, cores at the peak minute %.4f\n", w.Wait.P99, w.Wait.Max, w.Busy, w.KeepsUp, w.Load, w.Cores)
	fmt.Printf("  latency  all p50 %.1f p95 %.1f p99 %.1f max %.0f s; to a shown track p50 %.1f p99 %.1f s (%d); new tracks p50 %.0f p99 %.0f s (%d); %d never named\n",
		w.Latency.P50, w.Latency.P95, w.Latency.P99, w.Latency.Max, w.Update.P50, w.Update.P99, w.Update.N, w.New.P50, w.New.P99, w.New.N, w.Unnamed)
	if !res.Finished {
		fmt.Printf("  NOT FINISHED: the budget of %v ran out after %.0f simulated minutes\n", *budget, res.Minutes)
	}
	fmt.Printf("  took %.0f s\n", res.Seconds)
	if *out == "" {
		return nil
	}
	b, err := json.MarshalIndent(struct {
		*lab.HotPathResult
		Input, Args string
		Hours       float64
		Model       any `json:",omitempty"`
	}{res, *in, strings.Join(args, " "), *hours, model}, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}

// parseClutter reads -clutter.
func parseClutter(s string, c *mht.Config) error {
	c.Clutter, c.LearnClutter, c.ClutterMap = 1, false, false
	for _, k := range strings.Split(s, ",") {
		switch {
		case k == "fixed" || k == "":
		case k == "learn":
			c.LearnClutter = true
		case k == "map":
			c.LearnClutter, c.ClutterMap = true, true
		case strings.HasPrefix(k, "x"):
			v, err := strconv.ParseFloat(k[1:], 64)
			if err != nil || v <= 0 {
				return fmt.Errorf("clutter %q: x and a positive factor", k)
			}
			c.Clutter = v
		default:
			return fmt.Errorf("clutter %q: fixed, learn, map, xK or learn,xK", s)
		}
	}
	return nil
}

// trainingSet loads the hours of a recording that a scorer is fitted on.
func trainingSet(path, fallback string, from, hours float64) (*lab.Recording, error) {
	if path == "" {
		path = fallback
	}
	r, err := lab.Load(path, time.Duration((from+hours)*float64(time.Hour)))
	if err != nil {
		return nil, err
	}
	cut := r.Start.Add(time.Duration(from * float64(time.Hour)))
	r.Items = slices.DeleteFunc(r.Items, func(it lab.Item) bool { return it.Header().Available.Before(cut) })
	n := 0
	for i := range r.Items {
		if r.Items[i].Detection != nil {
			n++
		}
	}
	fmt.Fprintf(os.Stderr, "fitting on %d detections of %s, hours %g to %g\n", n, path, from, from+hours)
	return r, nil
}
