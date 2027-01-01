package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/mht"
)

// uses reads a list such as features,reports,images,signals.
func uses(s string) (u fusion.Uses, err error) {
	for _, k := range strings.Split(s, ",") {
		switch k {
		case "", "kinematics":
		case "features":
			u.Features = true
		case "reports":
			u.Reports = true
		case "images":
			u.Images = true
		case "signals":
			u.Signals = true
		default:
			return u, fmt.Errorf("unknown kind of evidence %q", k)
		}
	}
	return u, nil
}

// eval replays a recording through tracker and fusion and scores it.
func eval(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to replay")
	hours := fs.Float64("hours", 0, "use only the first hours")
	with := fs.String("uses", "features,reports,images,signals", "kinds of evidence, separated by commas")
	cfg := fusion.DefaultConfig()
	fs.Float64Var(&cfg.Cut.Odd, "odd", cfg.Cut.Odd, "cut tracks where a hit is this far off (squared sigmas)")
	gap := fs.Float64("gap", 1, "factor on the gaps at which tracks are cut")
	out := fs.String("o", "", "file for the results as JSON")
	walk := fs.Int("walk", 30, "sweeps to estimate how sure matches are")
	name := fs.String("name", "", "label of the result")
	study := fs.String("study", "", "write here a library that has learned from entities that report their class")
	examples := fs.String("examples", "", "write here what happened to some entities that the tracker lost often")
	hook := fs.Bool("hook", false, "let the tracker ask for scores")
	tracker := fs.String("tracker", feedtracker.NoFeatures, "what the tracker compares besides place and speed: "+strings.Join(feedtracker.Modes, ", "))
	kind := fs.String("tracker-kind", lab.GNN, "the tracker that the fusion runs behind: gnn (global nearest neighbour) or mht (multiple hypotheses, best hypothesis only; own features mean none)")
	var multi mht.Config
	multi.Flags(fs, "mht-")
	weight := fs.Float64("tracker-weight", 0, "weight of features in the state of the tracker, if not the learned one")
	most := fs.Float64("tracker-most", 0, "most that those features can speak for a match, if not the usual")
	least := fs.Float64("tracker-least", 0, "most that they can speak against one, negative")
	eager := fs.Float64("tracker-eager", 0, "add this to every score of the tracker, to compare at the same purity")
	oracle := fs.Float64("tracker-oracle", 0, "let the truth bend scores of the tracker by up to this much: the most that keeping other hypotheses could bring")
	tile := fs.Float64("tracker-tile", 0, "run one tracker for each region of so many degrees, with no handoff")
	fs.Float64Var(&cfg.Cut.Close, "close", 0, "let the tracker say where another choice was this near, and cut there")
	box := fs.String("box", "", "use only what is measured in this area: west,south,east,north")
	forget := fs.Float64("forget", cfg.Forget/3600, "hours without a sign after which an entity is forgotten")
	brief := fs.Bool("brief", false, "leave out how sure matches are and what was known when, which takes long on long recordings")
	lagged := fs.Bool("past", false, "with -brief, still measure what was known when")
	alone := fs.Bool("alone", false, "score the tracker only, without the fusion")
	library := fs.String("library", "", "library to use, instead of the one that comes with the program")
	fs.BoolVar(&cfg.Trust, "trust-feeds", true, "hold the feeds against radar and let the trust so learned weigh")
	before := fs.String("trust-before", "", "start from the trust that was learned before, in this file")
	keep := fs.String("trust-save", "", "write here the trust that was learned")
	l := fusion.Trained()
	fs.Float64Var(&l.Strays, "strays", l.Strays, "how many more things there are that no entity explains")
	model := fs.String("learned", "", "learned numbers to use, instead of those that come with the program")
	idsOut := fs.String("ids", "", "write here how public IDs, the sampler's own and the tracker's held up over time, as JSON")
	hold := fs.Int("id-hold", 2, "rounds that a merge or split must be seen before it is published")
	records := fs.String("records", "", "write here every version of every entity, one JSON record a line, as fusion run would")
	trace := fs.Bool("ids-trace", false, "with -ids, keep every sample and every change of identity")
	holdNew := fs.Int("id-hold-new", 1, "rounds that an entity made only of what is new must be seen before it has an ID")
	var mind lab.Mind
	mindText := fs.String("mind", "", "let the tracker change its mind, in events per track and hour, as swap=0.5,doubt=1,fragment=0.5,restart=0.2")
	fs.Uint64Var(&mind.Seed, "mind-seed", 1, "seed of the changes of mind")
	fs.Float64Var(&l.Hint, "hint", l.Hint, "weight of the tracker's own links")
	fs.Float64Var(&l.Join, "join", l.Join, "added to every link")
	fs.Float64Var(&l.Feature, "feature", l.Feature, "weight of features")
	fs.Float64Var(&l.Kinematic, "kinematic", l.Kinematic, "weight of kinematics")
	fs.Float64Var(&l.Tune.HRRTrust, "trust", l.Tune.HRRTrust, "power of one profile")
	fs.IntVar(&cfg.Draws, "draws", cfg.Draws, "sweeps of the sampler in a round")
	fs.Parse(args)
	var err error
	if cfg.Uses, err = uses(*with); err != nil {
		return err
	}
	if err := mind.Parse(*mindText); err != nil {
		return err
	}
	for i := range cfg.Cut.Gap {
		cfg.Cut.Gap[i] *= *gap
	}
	if *model != "" {
		b, err := os.ReadFile(*model)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, l); err != nil {
			return err
		}
		fs.Parse(args) // flags go over the file
	}
	libs := fusion.Physics()
	if *library != "" {
		b, err := os.ReadFile(*library)
		if err != nil {
			return err
		}
		if libs, err = fusion.DecodeLibraries(b); err != nil {
			return err
		}
	}
	cfg.Forget = *forget * 3600
	if *before != "" && cfg.Trust {
		if cfg.Before, err = readTrust(*before); err != nil {
			return err
		}
	}
	var area *lab.Box
	if *box != "" {
		area = new(lab.Box)
		if _, err := fmt.Sscanf(*box, "%f,%f,%f,%f", &area[0], &area[1], &area[2], &area[3]); err != nil {
			return fmt.Errorf("box %q: %w", *box, err)
		}
	}
	r, err := lab.LoadBox(*in, time.Duration(*hours*float64(time.Hour)), area)
	if err != nil {
		return err
	}
	began := time.Now()
	var rounds, work [3]int
	all := 0 // rounds
	cfg.Trace = func(pieces, nodes, streams int) {
		rounds[0]++
		all++
		work[0], work[1], work[2] = work[0]+pieces, work[1]+nodes, work[2]+streams
	}
	e := fusion.NewEngine(cfg, l, libs)
	e.IDs.Hold, e.IDs.HoldNew, e.IDs.Keep = *hold, *holdNew, true
	var watch *lab.IDWatch
	if *idsOut != "" {
		watch = r.IDs(600)
		watch.Trace = *trace
	}
	var keeper *lab.Keeper
	if *records != "" {
		if keeper, err = lab.Keep(*records); err != nil {
			return err
		}
	}
	e.Told = func() {
		if watch != nil {
			watch.Look(e)
		}
		if keeper != nil {
			keeper.Round(e)
		}
	}
	var made lab.MindCount
	var pts []feedtracker.Point
	var past *lab.Hindsight
	if *hook {
		pts = r.Together(ctx, e)
	} else {
		state := fusion.NewTrackFeatures(l, libs)
		if *weight > 0 {
			state.Weight = *weight
		}
		if *most > 0 {
			state.Most = *most
		}
		if *least < 0 {
			state.Least = *least
		}
		if *kind != lab.GNN && *kind != lab.MHT {
			return fmt.Errorf("there is no tracker called %q: gnn or mht", *kind)
		}
		if *kind == lab.MHT && *tracker == feedtracker.StateFeatures {
			if _, err := mht.New(mht.Config{Features: state}); err != nil {
				return err
			}
		}
		pts = r.Track(lab.Tracking{Kind: *kind, MHT: multi, Mode: *tracker, Features: state, Eager: *eager, Oracle: *oracle, Tile: *tile, Close: cfg.Cut.Close})
		pts, made = mind.Unsure(pts)
		if *alone {
			fmt.Printf("%-24s %v  (%.0f s)\n", *name, lab.ScoreIdentity(r.Pairs(lab.Sources(pts))), time.Since(began).Seconds())
			return ctx.Err()
		}
		hour := 0
		if !*brief || *lagged {
			past = r.Hindsight(pts)
		}
		r.Fuse(ctx, e, pts, func(now float64) {
			if past != nil {
				past.Look(now, e)
			}
			if h := int(now-float64(r.Start.Unix())) / 3600; h > hour {
				hour = h
				fmt.Fprintf(os.Stderr, "%s: hour %d after %.0f s, a round looks at %d pieces, %d nodes, %d addresses\n", *name, h, time.Since(began).Seconds(),
					work[0]/max(1, rounds[0]), work[1]/max(1, rounds[0]), work[2]/max(1, rounds[0]))
				rounds, work = [3]int{}, [3]int{}
			}
		})
	}
	if keeper != nil {
		if err := keeper.Close(); err != nil {
			return err
		}
	}
	if ctx.Err() != nil {
		return ctx.Err() // half a replay is no result
	}
	if *study != "" {
		better, looks := r.Study(e)
		fmt.Printf("%.0f looks at entities that say what they are\n", looks)
		b, err := better.Encode()
		if err != nil {
			return err
		}
		if err := os.WriteFile(*study, b, 0o644); err != nil {
			return err
		}
	}
	if watch != nil {
		ir := &lab.IDReport{Name: *name, Hours: r.End.Sub(r.Start).Hours(), Hold: *hold, HoldNew: *holdNew, Mind: mind, Made: made, Cutter: e.Minds(),
			Scores: watch.Scores(r, cfg.Every), Flicker: lab.Flickers(e.IDs.Log, 3600)}
		ir.Flicker.Hours = ir.Hours
		if *trace {
			ir.Samples, ir.Events = watch.Samples, e.IDs.Log
		}
		ir.Frozen = float64(e.IDs.Frozen) / float64(max(1, all))
		ir.Flicker.MsPerRound = float64(e.IDs.Took.Microseconds()) / 1000 / float64(max(1, all))
		if b, err := json.Marshal(e.IDs); err == nil {
			ir.State, ir.IDs = len(b), len(e.IDs.IDs)
		}
		showIDs(ir)
		b, err := json.MarshalIndent(ir, "", " ")
		if err == nil {
			err = os.WriteFile(*idsOut, b, 0o644)
		}
		if err != nil {
			return err
		}
	}
	if !*brief {
		e.Doubt(0, *walk)
	}
	if *examples != "" {
		b, err := json.Marshal(r.Examples(pts, e, 60))
		if err == nil {
			err = os.WriteFile(*examples, b, 0o644)
		}
		if err != nil {
			return err
		}
	}
	if c := e.Checks(); c != nil && *keep != "" {
		b, err := json.Marshal(c.State())
		if err != nil {
			return err
		}
		if err := os.WriteFile(*keep, b, 0o644); err != nil {
			return err
		}
	}
	rep := lab.Measure(r, pts, e)
	rep.Name, rep.Seconds = *name, time.Since(began).Seconds()
	if past != nil {
		rep.Lag = past.Results()
	}
	show(rep)
	if *out != "" {
		b, err := json.MarshalIndent(rep, "", " ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(*out, b, 0o644); err != nil {
			return err
		}
	}
	return ctx.Err()
}

func show(r *lab.Report) {
	fmt.Printf("%-24s %v\n", "tracker alone", r.Tracker)
	fmt.Printf("%-24s %v  (%.0f s)\n", r.Name, r.Fused, r.Seconds)
	fmt.Printf("%-24s %v\n", "  pieces", r.Pieces)
	for _, g := range slices.Sorted(maps.Keys(r.FusedGroups)) {
		b, a := r.TrackerGroups[g], r.FusedGroups[g]
		k := r.Known[g]
		fmt.Printf("  %-22s %4d entities %6d detections  F1 %.3f to %.3f  purity %.3f to %.3f  ids/entity %.2f to %.2f  known near %.2f to %.2f\n",
			g, a.Entities, a.Detections, b.F1, a.F1, b.Purity, a.Purity, b.PerEntity, a.PerEntity, k[0].Near, k[1].Near)
	}
	fmt.Printf("  place, all               tracker %+v\n                           fused   %+v\n", r.Known["all"][0], r.Known["all"][1])
	fmt.Printf("  class                    tracker %+v\n                           fused   %+v\n", r.TrackClass, r.Class)
	for i, k := range r.Lag["all"] {
		q := r.Lag["silent"][i]
		fmt.Printf("  known near %4.0f min ago   tracker %.3f, fused %.3f; silent ones %.3f, %.3f\n", lab.Lags[i]/60, k[0].Near, k[1].Near, q[0].Near, q[1].Near)
	}
	for _, x := range r.Returns {
		if x.True > 0 || x.Joined > 0 {
			fmt.Printf("  back after %4.1f h       %5d, %5d joined again; %5d joins, %5d right\n", x.From, x.True, x.Kept, x.Joined, x.Right)
		}
	}
	fmt.Printf("  remembered %.0f entities\n", r.Remembered)
	fmt.Printf("  signals %+v  loose detections %+v\n  chances %v\n", r.Signals, r.Loose, r.Calibration)
	if c := r.Checks; c != nil {
		for _, k := range slices.Sorted(maps.Keys(c.Kinds)) {
			s := c.Kinds[k]
			fmt.Printf("  %-15s %4d told it, %4d found (median %.1f h after); %4d findings, %4d right\n", k, s.Liars, s.Found, s.Delay, s.Findings, s.Right)
		}
		for _, k := range slices.Sorted(maps.Keys(c.Trust)) {
			fmt.Printf("  trust %-28s %.3f\n", k, c.Trust[k])
		}
		for _, k := range slices.Sorted(maps.Keys(c.Classifiers)) {
			x := c.Classifiers[k]
			truly := "-" // the truth is only held against what names one class
			if strings.HasPrefix(k, feed.Classification+"/") {
				truly = fmt.Sprintf("%.2f", x.Truly)
			}
			fmt.Printf("  classifier %-28s says %.2f, estimated right %.2f, truly %s (%d judged)\n", k, x.Said, x.Estimated, truly, x.N)
		}
		for _, x := range c.Offsets {
			if x.Applied || x.N > 0 && math.Hypot(x.TrueEast, x.TrueNorth) > 100 {
				fmt.Printf("  offset %-8s %-16s true %6.0f %6.0f  estimated %6.0f %6.0f ± %.0f (%d) applied %v\n", x.Feed, x.Sensor, x.TrueEast, x.TrueNorth, x.East, x.North, x.Sigma, x.N, x.Applied)
			}
		}
		fmt.Printf("  reports joined to radar of their own sender %d of %d\n", c.Streams.Right, c.Streams.All)
	}
}

// readTrust reads trust that was learned before. A file that is not there is no
// trust to start from.
func readTrust(path string) (*fusion.TrustState, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	s := &fusion.TrustState{}
	return s, json.Unmarshal(b, s)
}

// gate scores the flagging of false alarms on a recording.
func gate(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to flag")
	out := fs.String("o", "", "file for the results as JSON")
	fs.Parse(args)
	r, err := lab.Load(*in, 0)
	if err != nil {
		return err
	}
	s := r.ScoreGate(fusion.Trained())
	fmt.Printf("%d false alarms, %d detections of something, AUC %.4f, flags on [false, true] ones: %v\n", s.False, s.True, s.AUC, s.ByFlag)
	if *out == "" {
		return nil
	}
	b, err := json.MarshalIndent(s, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}

func showIDs(r *lab.IDReport) {
	fmt.Printf("  IDs over time (hold %d, new %d, %.1f IDs wait a round; tracker changed its mind: %+v; fusion saw %+v)\n", r.Hold, r.HoldNew, r.Frozen, r.Made, r.Cutter)
	for _, s := range r.Scores {
		fmt.Printf("  %-9s %5d entities %7.0f h: %5d changes (%d back), %.3f per entity and hour, %.2f IDs each (most %d), kept one %.3f; %6d IDs, purity %.3f, impure %.3f; F1 over time %.3f, as issued %.3f\n",
			s.Kind, s.Entities, s.EntityHours, s.Switches, s.Returns, s.PerHour, s.Distinct, s.Most, s.Once, s.IDs, s.Purity, s.Impure, s.OverTime.F1, s.Issued.F1)
	}
	f := r.Flicker
	fmt.Printf("  public IDs: %d new, %d splits (%d undone within the hour), %d merges (%d undone), %d ended; %.1f ms a round; saved, the registry of %d IDs takes %d kB\n",
		f.New, f.Splits, f.SplitsUndone, f.Merges, f.MergesUndone, f.Ended, f.MsPerRound, r.IDs, r.State/1000)
}
