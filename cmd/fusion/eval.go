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
	"github.com/jmbrittain25/multi-int-tracker/internal/hotstate"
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
	studyFrom := fs.String("study-from", "", "with -study or -teach, the library to teach, if not the one in use")
	teach := fs.String("teach", "", "write here a library taught while the fusion ran, as the service does")
	teachLooks := fs.String("teach-looks", "", "write here the looks that were taught while the fusion ran, for fusion library -teach")
	examples := fs.String("examples", "", "write here what happened to some entities that the tracker lost often")
	hook := fs.Bool("hook", false, "let the tracker ask for scores")
	harsh := fs.String("rcs-harsh", "", "make RCS harsher before tracker and fusion see it: none, mild, harsh, or aspect=4,corr=3,grazing=5,sat=2,dof=4,seed=1 (docs/hotpath/RCS.md)")
	fromHours := fs.Float64("from", 0, "leave out what came in the first hours, to replay a later window")
	hot := fs.String("hot", "", "for the trade study, put features on the hot path in one of these ways: "+strings.Join(lab.HotWays, ", "))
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
	forget := fs.Float64("forget", 0, "hours without a sign after which an entity can no longer be joined, for all; 0: as the settings say")
	settingsFile := fs.String("settings", "", "settings of joining, as JSON (see docs/fusion/settings.example.json)")
	threshold := fs.Float64("threshold", 0, "least probability of a join, for all; 0: as the settings say")
	window := fs.Bool("window", true, "keep only what can still be joined in the working set")
	late := fs.Float64("late", 0, "hours that data may come late and still find its entity in the window; 0: as the settings say")
	learnSet := fs.Bool("learn-settings", true, "learn what the settings leave open from the fusion's own evidence")
	tuned := fs.String("settings-before", "", "start from the settings learned before, in this file")
	tunedSave := fs.String("settings-save", "", "write here the settings that were learned")
	freeze := fs.Bool("settings-freeze", false, "keep the learned settings as they were at the start")
	trace := fs.String("trace", "", "write here, for each hour, the working set, time and memory, and the levels of settings in use, as JSON lines")
	brief := fs.Bool("brief", false, "leave out how sure matches are and what was known when, which takes long on long recordings")
	lagged := fs.Bool("past", false, "with -brief, still measure what was known when")
	alone := fs.Bool("alone", false, "score the tracker only, without the fusion")
	library := fs.String("library", "default", "library to use: a file, or one that comes with the program (default, taught, simulator, generic)")
	fs.BoolVar(&cfg.Trust, "trust-feeds", true, "hold the feeds against radar and let the trust so learned weigh")
	before := fs.String("trust-before", "", "start from the trust that was learned before, in this file")
	keep := fs.String("trust-save", "", "write here the trust that was learned")
	l := fusion.Trained()
	fs.Float64Var(&l.Strays, "strays", l.Strays, "how many more things there are that no entity explains")
	model := fs.String("learned", "", "learned numbers to use, instead of those that come with the program")
	idsOut := fs.String("ids", "", "write here how public IDs, the sampler's own and the tracker's held up over time, as JSON")
	hold := fs.Int("id-hold", 2, "rounds that a merge or split must be seen before it is published")
	records := fs.String("records", "", "write here every version of every entity, one JSON record a line, as fusion run would")
	idsTrace := fs.Bool("ids-trace", false, "with -ids, keep every sample and every change of identity")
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
	var mw multiFlags
	mw.flags(fs)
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
	libs, err := loadLibrary(*library)
	if err != nil {
		return err
	}
	if err := mw.apply(&cfg, l); err != nil {
		return err
	}
	cfg.Forget = *forget * 3600
	if cfg.Settings, err = fusion.ReadSettings(*settingsFile); err != nil {
		return err
	}
	if *threshold > 0 {
		if err := cfg.Settings.SetThreshold(*threshold); err != nil {
			return err
		}
	}
	cfg.Settings.Window.Off = !*window
	if *late > 0 {
		cfg.Settings.Window.Late = fusion.Duration(*late * 3600)
	}
	cfg.Settings.Learn.Off = !*learnSet
	if *tuned != "" {
		if cfg.Tuned, err = readTuned(*tuned); err != nil {
			return err
		}
	}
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
	if *fromHours > 0 {
		r.DropBefore(time.Duration(*fromHours * float64(time.Hour)))
	}
	if h, err := hotstate.Harshness(*harsh); err != nil {
		return err
	} else if h != nil {
		fmt.Fprintf(os.Stderr, "harsh RCS %q adds %.2f dB, one sigma\n", h.Name, r.Harshen(h))
		if _, ok := hotstate.GateTuned[h.Name]; ok {
			hotstate.GateSetting = h.Name // as tuned on the base run with the same RCS
		}
	}
	began := time.Now()
	var rounds, work [3]int
	all := 0 // rounds
	cfg.Trace = func(pieces, nodes, streams int) {
		rounds[0]++
		all++
		work[0], work[1], work[2] = work[0]+pieces, work[1]+nodes, work[2]+streams
	}
	tr, err := newTracer(*trace)
	if err != nil {
		return err
	}
	cfg.Told = tr.round
	e := fusion.NewEngine(cfg, l, libs)
	tr.e = e
	e.Graph.Archive()
	if t := e.Tuner(); t != nil {
		t.Freeze = *freeze
	}
	from := libs
	if *studyFrom != "" {
		if from, err = loadLibrary(*studyFrom); err != nil {
			return err
		}
	}
	if *teach != "" || *teachLooks != "" {
		e.Teach(fusion.NewStudy(from))
	}
	e.IDs.Hold, e.IDs.HoldNew, e.IDs.Keep = *hold, *holdNew, true
	var watch *lab.IDWatch
	if *idsOut != "" {
		watch = r.IDs(600)
		watch.Trace = *idsTrace
	}
	var keeper *lab.Keeper
	if *records != "" {
		if keeper, err = lab.Keep(*records); err != nil {
			return err
		}
	}
	var revised [2]int // verdicts on false alarms revised, and of those flagged
	e.Told = func() {
		tr.round()
		if watch != nil {
			watch.Look(e)
		}
		if keeper != nil {
			keeper.Round(e)
		}
		for _, v := range e.Revised() { // as the service would write them
			revised[0]++
			if v.FalseProb > 0.5 {
				revised[1]++
			}
		}
	}
	var made lab.MindCount
	var pts []feedtracker.Point
	var past *lab.Hindsight
	var cost *lab.Cost
	hour := 0
	each := func(now float64) {
		if past != nil {
			past.Look(now, e)
		}
		if h := int(now-float64(r.Start.Unix())) / 3600; h > hour {
			hour = h
			fmt.Fprintf(os.Stderr, "%s: hour %d after %.0f s, a round looks at %d pieces, %d nodes, %d addresses\n", *name, h, time.Since(began).Seconds(),
				work[0]/max(1, rounds[0]), work[1]/max(1, rounds[0]), work[2]/max(1, rounds[0]))
			rounds, work = [3]int{}, [3]int{}
		}
	}
	switch {
	case *hot != "":
		if !slices.Contains(lab.HotWays, *hot) {
			return fmt.Errorf("no way %q to put features on the hot path; there are %s", *hot, strings.Join(lab.HotWays, ", "))
		}
		pts, cost = r.Run(ctx, e, lab.Hot{Way: *hot, Learned: l, Libs: libs, Tracking: lab.Tracking{Kind: *kind, MHT: multi, Eager: *eager, Close: cfg.Cut.Close}}, each)
	case *hook:
		pts = r.Together(ctx, e)
	default:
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
		if !*brief || *lagged {
			past = r.Hindsight(pts)
		}
		r.Fuse(ctx, e, pts, each)
	}
	if keeper != nil {
		if err := keeper.Close(); err != nil {
			return err
		}
	}
	if ctx.Err() != nil {
		return ctx.Err() // half a replay is no result
	}
	if err := tr.close(); err != nil {
		return err
	}
	if t := e.Tuner(); t != nil && *tunedSave != "" {
		b, err := json.MarshalIndent(t.State, "", " ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(*tunedSave, b, 0o644); err != nil {
			return err
		}
	}
	if t := e.Tuner(); t != nil {
		fmt.Printf("%-24s returns %d, joins judged %d\n", "settings learned from", t.Counted[0], t.Counted[1])
		for _, k := range e.Graph.Settings.Levels() {
			if x, ok := t.State.Learned[k]; ok {
				fmt.Printf("  learned %-28s horizon %6.1f h  threshold %.3f  (%.0f gaps, %.0f joins)\n", k, x.Horizon/3600, x.Threshold, x.Gaps, x.Joins)
			}
		}
	}
	if slept, woken := e.Slept(); slept > 0 {
		fmt.Printf("%-24s %d entities left the working set, %d addresses came back\n", "window", slept, woken)
	}
	if *study != "" {
		better, looks := r.Study(e, from)
		fmt.Printf("%.0f looks at entities that say what they are\n", looks)
		b, err := better.Encode()
		if err != nil {
			return err
		}
		if err := os.WriteFile(*study, b, 0o644); err != nil {
			return err
		}
	}
	if s := e.Study(); s != nil {
		fmt.Printf("%.0f looks taught while the fusion ran\n", s.Seen)
		if err := writeStudy(s, *teach, *teachLooks); err != nil {
			return err
		}
	}
	if watch != nil {
		ir := &lab.IDReport{Name: *name, Hours: r.End.Sub(r.Start).Hours(), Hold: *hold, HoldNew: *holdNew, Mind: mind, Made: made, Cutter: e.Minds(),
			Scores: watch.Scores(r, cfg.Every), Flicker: lab.Flickers(e.IDs.Log, 3600)}
		ir.Flicker.Hours = ir.Hours
		if *idsTrace {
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
	e.Graph.Restore() // what left the working set counts too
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
	rep.Noise = lab.Noise(r, e)
	rep.MultiLook, rep.MultiWeights = e.MultiLook(), e.MultiWeights()
	if rep.MultiLook != "" {
		c := e.MultiCost()
		rep.MultiCost = &c
		c.Revised, c.RevisedFlagged = revised[0], revised[1]
		fmt.Printf("  looks together: %d sets of pieces of %.1f looks and %d of entities read in %.1f s (%.1f ms a round of %d); %d join terms asked, %d compared; %d verdicts revised, %d of them to probably false\n",
			c.Sets, c.Looks, c.Entities, c.Seconds, 1000*c.Seconds/float64(max(1, all)), all, c.Joins, c.Compared, c.Revised, c.RevisedFlagged)
	}
	if past != nil {
		rep.Lag = past.Results()
	}
	show(rep)
	res := result{Report: rep, Hot: cost, Changes: [2]lab.Changes{r.CountChanges(lab.Sources(pts)), r.CountChanges(lab.Entities(e))}}
	res.Library = libs.Info
	for i, k := range []string{"tracker", "fused"} {
		c := res.Changes[i]
		fmt.Printf("  %-22s %.2f swaps and %.2f breaks for each 1000 detections; %d entities swapped, %d broken\n", "changes, "+k, c.Per1000[0], c.Per1000[1], c.EntitiesSwap, c.EntitiesBroken)
	}
	if cost != nil {
		fmt.Printf("  hot path %-13s %.1f µs for each detection, %.2f comparisons; handoff %v bytes; hints %.0f bytes a round for %.0f tracks; request %d bytes, answer %d\n",
			cost.Way, cost.PerDetection, cost.Pairs, cost.Handoff, cost.HintBytes[0], cost.HintTracks, cost.Request, cost.Response)
	}
	if *out != "" {
		b, err := json.MarshalIndent(res, "", " ")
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
	if r.MultiLook != "" {
		fmt.Printf("  looks read together by %s, weights %+v\n", r.MultiLook, r.MultiWeights)
	}
	for _, k := range slices.Sorted(maps.Keys(r.Noise)) {
		x := r.Noise[k]
		fmt.Printf("  noise flags %-17s %6d false alarms, %6d real; flagged %6d, precision %.3f, recall %.3f, AUC %.4f\n", k, x.Noise, x.Real, x.Flagged, x.Precision, x.Recall, x.AUC)
	}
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
			fmt.Printf("  classifier %-28s says %.2f, estimated right %.2f, truly %s (%d judged, by %v; %d blamed, %d credited wrongly)\n", k, x.Said, x.Estimated, truly, x.N, x.Judged, x.Blamed, x.Credited)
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

// result is what eval writes.
type result struct {
	*lab.Report
	Library fusion.LibraryInfo
	Hot     *lab.Cost `json:",omitempty"`
	// Changes of identity along each entity: of the tracker, then of the fusion.
	Changes [2]lab.Changes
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
