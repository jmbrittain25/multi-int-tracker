package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/live"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/shard"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func envInt(k string, d int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return v
	}
	return d
}

// liveRun works beside a tracker, on the files in S3.
func liveRun(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("in", env("FEED_IN_PREFIX", "runs/demo/in"), "prefix to read measurement files from")
	tracks := fs.String("tracks", env("FUSION_TRACKS_PREFIX", "runs/demo/out"), "prefix that the tracker writes to")
	out := fs.String("out", env("FUSION_OUT_PREFIX", "runs/demo/fusion"), "prefix to write to")
	with := fs.String("uses", env("FUSION_USES", "features,reports,images,signals"), "kinds of evidence, separated by commas")
	forget := fs.String("forget", env("FUSION_FORGET", ""), "how long an entity without a sign can still be joined, for all, such as 12h or 2d; empty: as the settings say")
	settingsFile := fs.String("settings", env("FUSION_SETTINGS", ""), "settings of joining, a JSON file (see docs/fusion/settings.example.json)")
	tuned := fs.String("settings-state", env("FUSION_SETTINGS_STATE", "fusion/settings-learned.json"), "key where learned settings are kept for the next run; empty keeps none")
	tunedFresh := fs.Bool("settings-fresh", env("FUSION_SETTINGS_FRESH", "") == "true", "start without the settings that earlier runs learned")
	model := fs.String("learned", env("FUSION_LEARNED", ""), "learned numbers to use, instead of those that come with the program")
	trust := fs.Bool("trust-feeds", env("FUSION_TRUST", "on") != "off", "hold the feeds against radar and let the trust so learned weigh")
	state := fs.String("trust-state", env("FUSION_TRUST_STATE", "fusion/trust-state.json"), "key where the learned trust is kept for the next run; empty keeps none")
	fresh := fs.Bool("trust-fresh", env("FUSION_TRUST_FRESH", "") == "true", "start without the trust that earlier runs learned")
	every := fs.Int("checkpoint-every", envInt("FUSION_CHECKPOINT_EVERY", 12), "rounds between two checkpoints, from which a restart goes on; 0 writes none")
	keep := fs.Int("checkpoint-keep", envInt("FUSION_CHECKPOINT_KEEP", 3), "checkpoints to keep")
	cells := fs.String("cells", env("FUSION_CELLS", ""), "share the work among replicas by cells of the area, such as 3x3; empty: one process does all")
	area := fs.String("area", env("FUSION_AREA", "21,29,38,42"), "area of the cells: west,south,east,north")
	band := fs.Float64("band", envFloat("FUSION_BAND", 0.5), "degrees around its cell that the engine of a cell reads too")
	host, _ := os.Hostname()
	replica := fs.String("replica", env("FUSION_REPLICA", host), "name of this replica among the others")
	metrics := fs.String("metrics", env("FUSION_METRICS_ADDR", ":9090"), "address for /metrics, /backlog, /healthz and /readyz; empty: none")
	library := fs.String("library", env("FUSION_LIBRARY", "default"), "library of radar signatures: a file, or one that comes with the program (default, taught, simulator, generic)")
	teach := fs.Bool("teach", env("FUSION_TEACH", "on") != "off", "gather looks at entities that say what they are, for the next library")
	var mw multiFlags
	mw.flags(fs)
	fs.Parse(args)
	o := live.Options{In: strings.Trim(*in, "/"), Tracks: strings.Trim(*tracks, "/"), Out: strings.Trim(*out, "/"),
		Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(), Model: fusion.Trained(), Libs: fusion.Physics()}
	o.Config.Draws = 6
	o.Config.Trust, o.TrustState, o.TrustFresh, o.Teach = *trust, strings.Trim(*state, "/"), *fresh, *teach
	o.CheckpointEvery, o.CheckpointKeep = *every, *keep
	var err error
	if o.Libs, err = loadLibrary(*library); err != nil {
		return err
	}
	if *forget != "" {
		memory, err := fusion.ParseDuration(*forget)
		if err != nil || memory <= 0 {
			return fmt.Errorf("forget: %q is no time such as 12h", *forget)
		}
		o.Config.Forget = float64(memory)
	}
	if o.Config.Settings, err = fusion.ReadSettings(*settingsFile); err != nil {
		return err
	}
	o.SettingsState, o.SettingsFresh = strings.Trim(*tuned, "/"), *tunedFresh
	if o.Config.Uses, err = uses(*with); err != nil {
		return err
	}
	if *model != "" {
		if o.Model, err = fusion.ReadLearned(*model); err != nil {
			return err
		}
	}
	if err := mw.apply(&o.Config, o.Model); err != nil {
		return err
	}
	s, err := objstore.Open(objstore.FromEnv())
	if err != nil {
		return err
	}
	if err := s.EnsureBucket(ctx); err != nil {
		return err
	}
	serve := func(report func() live.Report) {
		if *metrics == "" {
			return
		}
		go func() {
			if err := live.Serve(ctx, *metrics, report); err != nil {
				slog.Warn("metrics", "err", err)
			}
		}()
	}
	if *cells == "" {
		status := new(live.Status)
		o.Status = status
		go live.Watch(ctx, s, 15*time.Second, map[string][]string{o.In: {feed.MTI}, o.Tracks: {feed.Tracks}}, status.Seen)
		serve(func() live.Report {
			c := status.Get()
			return live.Report{Replica: *replica, Cells: []live.CellStatus{c}, BehindSum: c.Behind, BehindMax: c.Behind,
				Waiting: c.Waiting, Replicas: 1, Ready: c.Ready, Alive: true}
		})
		return live.Run(ctx, s, o)
	}
	g, err := shard.ParseGrid(*cells, *area, *band)
	if err != nil {
		return err
	}
	rep, err := shard.New(s, shard.Options{Live: o, Grid: g, Replica: *replica})
	if err != nil {
		return err
	}
	serve(rep.Report)
	return rep.Run(ctx)
}

func envFloat(k string, d float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(k), 64); err == nil {
		return v
	}
	return d
}
