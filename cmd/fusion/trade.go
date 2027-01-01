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

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
)

// trade measures what the ways of putting features on the hot path cost, apart
// from what they bring: CPU for each pair of track and detection, and the time
// of a call to a scoring service. What they bring is measured by eval -hot.
func trade(ctx context.Context, fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to take detections from")
	hours := fs.Float64("hours", 1, "use only the first hours")
	n := fs.Int("n", 3000, "detections to measure with")
	library := fs.String("library", "default", "library: a file, or one that comes with the program")
	rates := fs.String("rates", "", "calls a second to a scoring service, separated by commas; empty: the rate of the recording, and 5000")
	pairs := fs.Float64("pairs", 1.2, "candidate tracks for each detection, as eval -hot says")
	conns := fs.Int("conns", 16, "connections to the scoring service")
	seconds := fs.Float64("seconds", 15, "how long to call the service at each rate")
	out := fs.String("o", "", "file for the results as JSON")
	fs.Parse(args)
	libs, err := loadLibrary(*library)
	if err != nil {
		return err
	}
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	dets := r.Detections(*n)
	all := len(r.Detections(0))
	perSecond := float64(all) / r.End.Sub(r.Start).Seconds()
	fmt.Printf("%d detections in %.1f h: %.1f a second\n", all, r.End.Sub(r.Start).Hours(), perSecond)
	res := struct {
		PerSecond float64
		Pairs     []lab.PairCost
		Latency   []lab.Latency
		Library   string
	}{PerSecond: perSecond, Library: libs.ID()}
	res.Pairs = lab.PairCosts(dets, fusion.Trained(), libs)
	for _, p := range res.Pairs {
		fmt.Printf("%-12s compare %7.1f µs, take %7.1f µs of CPU for a pair (%d)\n", p.Way, p.Compare, p.Take, p.N)
	}
	want := []float64{perSecond, 5000}
	if *rates != "" {
		want = nil
		for _, s := range strings.Split(*rates, ",") {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil {
				return err
			}
			want = append(want, v)
		}
	}
	for _, rate := range want {
		for _, scoring := range []bool{false, true} {
			l, err := lab.ServiceLatency(ctx, dets, fusion.Trained(), libs, rate, *pairs, scoring, *conns, time.Duration(*seconds*float64(time.Second)))
			if err != nil {
				return err
			}
			res.Latency = append(res.Latency, l)
			fmt.Printf("service at %6.0f calls/s, scoring %-5v: %6d calls, p50 %.2f ms, p99 %.2f ms, most %.1f ms; %d bytes a request, %d late\n",
				rate, scoring, l.Calls, l.P50, l.P99, l.Max, l.Bytes, l.Late)
		}
	}
	if *out == "" {
		return nil
	}
	b, err := json.MarshalIndent(res, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}
