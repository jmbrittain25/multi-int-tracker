package tracker

import (
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/parquet-go/parquet-go"

	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// testdata holds 40 minutes of 100 objects without false alarms, made with
// `sim scenario -duration 40m -start 2026-01-01T00:00:00Z` of multi-int-sim and
// the settings seed 5, ground 40, maritime 30, air 30, false_alarm_rate 0.
func load[T any](t testing.TB, name string) []T {
	rows, err := parquet.ReadFile[T]("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return rows
}

// The tracker must follow objects closely, and its stated uncertainty must
// match its real errors.
func TestTrackerFollowsTruth(t *testing.T) {
	var ms []wire.Measurement
	for _, r := range load[wire.MeasurementRow](t, "measurements.parquet") {
		ms = append(ms, r.Measurement())
	}
	truth := map[int64][]wire.TruthRow{}
	for _, g := range load[wire.TruthRow](t, "truth.parquet") {
		truth[g.T] = append(truth[g.T], g)
	}
	tr := New(Defaults())
	var reports []wire.Track
	for until := ms[0].T/1000*1000 + 1000; len(ms) > 0; until += 1000 {
		n := 0
		for n < len(ms) && ms[n].T < until {
			n++
		}
		reports = append(reports, tr.Process(ms[:n], until)...)
		ms = ms[n:]
	}
	in, all := 0, 0
	var errs []float64
	for _, r := range reports {
		best := math.Inf(1)
		var bt wire.TruthRow
		for _, g := range truth[r.T] {
			if g.Kind == r.Kind.String() {
				if d := geo.Distance(r.Lon, r.Lat, g.Lon, g.Lat); d < best {
					best, bt = d, g
				}
			}
		}
		if best > 20e3 {
			continue
		}
		errs = append(errs, best)
		e, nn := geo.Offset(r.Lon, r.Lat, bt.Lon, bt.Lat)
		rot := geo.ENU(r.Lon, r.Lat)
		p := geo.Cov3{float64(r.Cov[0]), float64(r.Cov[1]), float64(r.Cov[2]), float64(r.Cov[6]), float64(r.Cov[7]), float64(r.Cov[11])}.Rotate(&rot)
		det := p[0]*p[3] - p[1]*p[1]
		if m := (e*e*p[3] - 2*e*nn*p[1] + nn*nn*p[0]) / det; m < 5.99 {
			in++
		}
		all++
	}
	if all < 500 {
		t.Fatalf("only %d of %d reports are at a time and near a place of the truth", all, len(reports))
	}
	slices.Sort(errs)
	med, share := errs[len(errs)/2], float64(in)/float64(all)
	t.Logf("%d reports, median error %.0f m, 95%% error %.0f m, %.1f%% inside the 95%% ellipse", all, med, errs[len(errs)*95/100], share*100)
	if med > 150 || share < 0.85 {
		t.Error("tracker is worse than expected")
	}
}

// With S3 at hand: tracking a recording leaves the same tracks each time.
func TestRecording(t *testing.T) {
	if os.Getenv("S3_ENDPOINT") == "" {
		t.Skip("S3_ENDPOINT is not set")
	}
	ctx := t.Context()
	s, err := objstore.Open(objstore.FromEnv())
	if err == nil {
		err = s.EnsureBucket(ctx)
	}
	if err != nil {
		t.Fatal(err)
	}
	prefix := "scenarios/tracker-test-" + time.Now().Format("150405.000000")
	defer s.RemoveAll(ctx, prefix+"/")
	b, err := os.ReadFile("testdata/measurements.parquet")
	if err == nil {
		err = s.Put(ctx, prefix+"/measurements/part-000001.parquet", b)
	}
	if err != nil {
		t.Fatal(err)
	}
	var tags []string
	for range 2 {
		if err := Recording(ctx, Defaults(), s, prefix); err != nil {
			t.Fatal(err)
		}
		list, err := s.List(ctx, prefix+"/tracks/")
		if err != nil || len(list) != 1 || list[0].Size < 10_000 {
			t.Fatalf("tracks: %v, %v", list, err)
		}
		tags = append(tags, list[0].ETag)
	}
	if tags[0] != tags[1] {
		t.Error("a second time gave other tracks")
	}
	if err := Recording(ctx, Defaults(), s, prefix+"-not-there"); err == nil {
		t.Error("tracked a recording that is not there")
	}
}
