package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/live"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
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
	fs.Parse(args)
	o := live.Options{In: strings.Trim(*in, "/"), Tracks: strings.Trim(*tracks, "/"), Out: strings.Trim(*out, "/"),
		Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(), Model: fusion.Trained(), Libs: fusion.Physics()}
	o.Config.Draws = 6
	o.Config.Trust, o.TrustState, o.TrustFresh = *trust, strings.Trim(*state, "/"), *fresh
	var err error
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
	s, err := objstore.Open(objstore.FromEnv())
	if err != nil {
		return err
	}
	if err := s.EnsureBucket(ctx); err != nil {
		return err
	}
	return live.Run(ctx, s, o)
}
