package lab

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/gate"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

type feedPosition = feed.Position

func levant(t *testing.T) *Recording {
	r, err := Load("testdata/levant.gob.zst", 0)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func hashPoints(pts []feedtracker.Point) string {
	h := sha256.New()
	for _, p := range pts {
		b, _ := json.Marshal(p)
		h.Write(b)
		h.Write([]byte{'\n'})
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

// With no gate and none of the new settings, the MHT writes exactly the points
// that it wrote before they were added: hashes of runs of commit 373fb13 on
// the same recording, by Track. The study's replay gives the same.
func TestHotPathSamePoints(t *testing.T) {
	r := levant(t)
	for _, c := range []struct {
		features, want string
		points         int
	}{
		{"none", "3bfa24b0c007ea09a55cc90e319916347438f7c0b06b3d814b5fa3b5ee5138f8", 3471},
		{"attributes", "b31e57f8fb63c74ea21d7bed0e5b64c6824df4366d8939323dacd6cac012cca4", 3571},
	} {
		tk := Tracking{Kind: MHT}
		if c.features == "attributes" {
			tk.Mode, tk.Features = feedtracker.StateFeatures, HotFeatures["attributes"]()
		}
		if got := r.Track(tk); len(got) != c.points || hashPoints(got) != c.want {
			t.Errorf("%s: Track gives %d points, not those of before", c.features, len(got))
		}
		res, err := r.HotPath(HotPath{Features: c.features})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Points) != c.points || hashPoints(res.Points) != c.want {
			t.Errorf("%s: the study gives %d points, not those of before", c.features, len(res.Points))
		}
		if !res.Finished || res.Load.Problems == 0 || len(res.Load.Samples) == 0 || res.CPU.Tracker.Mean <= 0 {
			t.Errorf("%s: the study measured nothing: %+v %+v", c.features, res.Load.Most, res.CPU)
		}
	}
}

// One core: jobs wait for those before them, and the queue empties when
// the core is idle.
func TestServe(t *testing.T) {
	arrive := []float64{0, 0, 0, 10, 100, 100.5}
	service := []float64{1, 1, 1, 1, 0.2, 0.2}
	start, end := Serve(arrive, service)
	if !slices.Equal(start, []float64{0, 1, 2, 10, 100, 100.5}) || !slices.Equal(end, []float64{1, 2, 3, 11, 100.2, 100.7}) {
		t.Fatalf("start %v end %v", start, end)
	}
	measured := []float64{-5, -5, -5, 5, 95, 95}
	q := queueOf(arrive, service, measured, []int{2, 2, -1, 3, -2, 5}, []bool{false, true, false, true, false, true})
	if q.Wait.Max != 2 || q.Wait.N != 6 || q.Busy != 3 || !q.KeepsUp || q.Unnamed != 1 {
		t.Errorf("wait %+v busy %g unnamed %d", q.Wait, q.Busy, q.Unnamed)
	}
	// Latency from measurement to the end of the job that named it: 3+5 twice,
	// 11-5, 100.7-95.
	if q.Latency.N != 4 || q.Latency.Max != 8 || q.Update.N != 3 || q.New.N != 1 || q.New.Max != 8 {
		t.Errorf("latency %+v, update %+v, new %+v", q.Latency, q.Update, q.New)
	}
	if math.Abs(q.Cores-4.0/60) > 1e-9 {
		t.Errorf("the busiest minute needs %g cores", q.Cores)
	}
	// A core that gets more than it can do falls behind, and is busy to the end.
	arrive, service = nil, nil
	for i := range 3000 {
		arrive = append(arrive, float64(i))
		service = append(service, 1.5)
	}
	q = queueOf(arrive, service, arrive, make([]int, 3000), make([]bool, 3000))
	most := Backlog{}
	for _, b := range q.Backlog {
		if b.Waiting > most.Waiting {
			most = b
		}
	}
	// At the last arrival, 1000 of 3000 are still waiting, 1500 s of work.
	if q.KeepsUp || most.Waiting < 990 || math.Abs(most.Work-1500) > 60 || q.Cores < 1.49 {
		t.Errorf("a core that falls behind: busy %g, keeps up %v, most backlog %+v, cores %g", q.Busy, q.KeepsUp, most, q.Cores)
	}
}

// Injected noise makes the share asked for, lies within the footprint of a
// real dwell, and is the same for the same seed.
func TestInject(t *testing.T) {
	r := levant(t)
	a, in := r.Inject(3, 1)
	b, _ := r.Inject(3, 1)
	c, _ := r.Inject(3, 2)
	if in.After != int(math.Round(3*float64(in.True))) || in.Added != in.After-in.Noise || len(a.Items) != len(r.Items)+in.Added {
		t.Fatalf("%+v, %d items from %d", in, len(a.Items), len(r.Items))
	}
	where := func(r *Recording) map[string]feedPosition {
		o := map[string]feedPosition{}
		for i := range r.Items {
			if d := r.Items[i].Detection; d != nil {
				o[d.ID] = d.Position
			}
		}
		return o
	}
	pb, pc := where(b), where(c)
	same, other := 0, 0
	for i := range a.Items {
		if a.Items[i].Note != InjectNote {
			continue
		}
		d := a.Items[i].Detection
		if len(a.Items[i].Entities) > 0 || !strings.HasPrefix(d.ID, "mti-j") {
			t.Fatalf("injected %s is not noise", d.ID)
		}
		if pb[d.ID] == d.Position {
			same++
		}
		if pc[d.ID] == d.Position {
			other++
		}
		if i > 0 && a.Items[i-1].Header().Available.After(d.Available) {
			t.Fatal("not in order of arrival")
		}
		// Near a real detection of its dwell, and seen from its platform.
		near := math.Inf(1)
		for j := range r.Items {
			if x := r.Items[j].Detection; x != nil && x.Dwell == d.Dwell && x.Mode == d.Mode {
				e, n := geo.Offset(x.Position.Lon, x.Position.Lat, d.Position.Lon, d.Position.Lat)
				near = min(near, math.Hypot(e, n))
			}
		}
		rng := geo.ToECEF(d.Position.Lon, d.Position.Lat, d.Position.Alt).Sub(d.Platform.Pos).Norm()
		if near > 400e3 || math.Abs(rng-d.Range) > 1 || d.Grazing <= 0 {
			t.Fatalf("%s lies %.0f km from its dwell, range %.0f against %.0f, grazing %.1f", d.ID, near/1000, rng, d.Range, d.Grazing)
		}
	}
	if same != in.Added || other > in.Added/10 {
		t.Errorf("the same seed repeats %d of %d, another %d", same, in.Added, other)
	}
}

// A perfect oracle in front of the tracker lets no noise through and loses
// nothing; the counts add up.
func TestHotPathGate(t *testing.T) {
	r, _ := levant(t).Inject(3, 1)
	s, _, err := NewScorer("oracle", r, r, OracleSpec{Catch: 1, Lose: 0, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.HotPath(HotPath{Gate: &gate.Gate{Scorer: s, Policy: gate.Drop}})
	if err != nil {
		t.Fatal(err)
	}
	dropped, seen := 0, 0
	for _, g := range res.ByKind {
		dropped += g.Dropped
		seen += g.Seen
	}
	if res.NoiseKept != 0 || res.TrueLost != 0 || dropped != res.Noise || seen != res.Detections || res.AUC != 1 {
		t.Errorf("kept %d noise, lost %d true, dropped %d of %d noise, AUC %g", res.NoiseKept, res.TrueLost, dropped, res.Noise, res.AUC)
	}
	if res.Quality.NoiseNamed != 0 || res.Quality.NoiseTracks != 0 {
		t.Errorf("noise reached the tracks: %+v", res.Quality)
	}
	plain, err := r.HotPath(HotPath{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("noise at 3 to 1: F1 %.3f without a gate, %.3f behind a perfect one; %d and %d tracks of noise; %.0f and %.0f µs for each detection",
		plain.Quality.Identity.F1, res.Quality.Identity.F1, plain.Quality.NoiseTracks, res.Quality.NoiseTracks, plain.CPU.PerDetection, res.CPU.PerDetection)
	if res.Quality.Identity.F1 <= plain.Quality.Identity.F1 || res.Load.Trees >= plain.Load.Trees {
		t.Error("a perfect gate should help and cost less")
	}
}

// The scorers of internal/hrr tell the simulator's noise from targets.
func TestHRRScorers(t *testing.T) {
	r := levant(t)
	for _, name := range []string{"rules", "prob", "snr", "cnn"} {
		s, _, err := NewScorer(name, r, r, OracleSpec{})
		if err != nil {
			t.Fatal(err)
		}
		res, err := r.HotPath(HotPath{Gate: &gate.Gate{Scorer: s, Policy: gate.Soft}})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: AUC %.3f, gate %.1f µs for each detection", name, res.AUC, res.CPU.Gate.Mean)
		if res.AUC < 0.8 || res.NoiseKept != res.Noise {
			t.Errorf("%s: AUC %.3f, kept %d of %d noise", name, res.AUC, res.NoiseKept, res.Noise)
		}
	}
}
