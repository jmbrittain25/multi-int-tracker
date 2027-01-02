package lab

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/snap"
	_ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi/multitest"
)

// TestRestartGivesSameOutput guards checkpoints: a replay that is stopped,
// written to a snapshot and taken up again from it in a new engine, several
// times, must write exactly what a replay that never stopped writes, and end in
// the same state. When this fails after a change to the state of the engine,
// the message names the first field that differs.
//
// It runs on the recording of TestFusionHelps (50 minutes, no signals). For a
// check that means more, SNAPSHOT_RUN names a recording and SNAPSHOT_HOURS how
// much of it to replay, such as /home/user/data/base.zst and 3, and
// SNAPSHOT_MULTILOOK a reader of many looks to use.
func TestRestartGivesSameOutput(t *testing.T) {
	path, hours := os.Getenv("SNAPSHOT_RUN"), 0.0
	if path == "" {
		path = "testdata/levant.gob.zst"
	} else if hours, _ = strconv.ParseFloat(os.Getenv("SNAPSHOT_HOURS"), 64); hours == 0 {
		hours = 3
	}
	r, err := Load(path, time.Duration(hours*float64(time.Hour)))
	if err != nil {
		t.Fatal(err)
	}
	pts := r.Kinematic()
	l, libs := fusion.Trained(), fusion.Physics()
	cfg := fusion.DefaultConfig()
	cfg.Trust, cfg.Count = true, true
	cfg.MultiLook = os.Getenv("SNAPSHOT_MULTILOOK") // such as stub

	// One that never stops.
	once := &writer{}
	a := once.start(cfg, l, libs)
	r.FuseFrom(t.Context(), a, pts, Position{}, nil)

	// One that stops after some rounds, each time into a new engine.
	rounds := len(once.rounds)
	stops := []int{1, rounds / 3, rounds / 2, 2 * rounds / 3}
	t.Logf("%d rounds; stops after rounds %v", rounds, stops)
	twice := &writer{}
	b := twice.start(cfg, l, libs)
	at := Position{}
	for _, k := range stops {
		var done bool
		at, done = r.FuseFrom(t.Context(), b, pts, at, func() bool { return len(twice.rounds) >= k })
		if done {
			t.Fatalf("the replay ended before round %d", k)
		}
		var buf bytes.Buffer
		began := time.Now()
		st, err := b.Snapshot(&buf)
		if err != nil {
			t.Fatal(err)
		}
		took, size := time.Since(began), buf.Len()
		c, err := twice.restore(&buf, cfg, l, libs)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("after round %d: %d objects, %d kB, written in %v, read in %v", len(twice.rounds), st.Objects, size/1000, took, time.Since(began)-took)
		if d := snap.Diff(b, c, builtIn(l, libs)); d != "" {
			t.Fatalf("after round %d, the engine read back from its snapshot differs: %s", len(twice.rounds), d)
		}
		b = c
	}
	r.FuseFrom(t.Context(), b, pts, at, nil)

	if len(once.rounds) != len(twice.rounds) {
		t.Fatalf("%d rounds without a stop, %d with", len(once.rounds), len(twice.rounds))
	}
	for i := range once.rounds {
		if once.rounds[i].sum != twice.rounds[i].sum {
			t.Fatalf("round %d (stops after %v) wrote otherwise:\n%s", i+1, stops, firstDifference(once.rounds[i].files, twice.rounds[i].files))
		}
	}
	a.IDs.Took, b.IDs.Took = 0, 0 // how long the registry took: a measurement, not state
	a.ForgetSetTime()
	b.ForgetSetTime()
	if d := snap.Diff(a, b, builtIn(l, libs)); d != "" {
		t.Fatalf("the engines end in other states: %s", d)
	}
	t.Logf("%d rounds wrote the same %d files", len(once.rounds), once.files)
}

// writer keeps what a round would write, as the service does: the records and
// track points of the entities that changed, those that ended, the findings and
// the trust.
type writer struct {
	e      *fusion.Engine
	rounds []round
	files  int
}

type round struct {
	sum   [32]byte
	files []string
}

func (w *writer) start(cfg fusion.Config, l *fusion.Learned, libs fusion.Libraries) *fusion.Engine {
	cfg.Told = w.tell
	w.e = fusion.NewEngine(cfg, l, libs)
	return w.e
}

func (w *writer) restore(buf *bytes.Buffer, cfg fusion.Config, l *fusion.Learned, libs fusion.Libraries) (*fusion.Engine, error) {
	cfg.Told = w.tell
	e, _, err := fusion.Restore(buf, cfg, l, libs)
	if err == nil {
		w.e = e
	}
	return e, err
}

func (w *writer) tell() {
	g := w.e.Graph
	var files []string
	put := func(v any) {
		b, err := json.Marshal(v)
		if err != nil {
			panic(err)
		}
		files = append(files, string(b))
	}
	for _, v := range w.e.IDs.News() {
		if v.Entity == nil {
			put(v.Bare(time.UnixMilli(int64(g.Now * 1000)).UTC()))
			continue
		}
		trail := v.Entity.Trail()
		put(g.Record(v.Entity, trail, &v, nil))
		if trail != nil && len(v.Entity.Nodes) > 0 && v.Status == feed.EntityOpen {
			put(g.Point(v.Entity, trail, v.ID, "confirmed"))
		}
	}
	if c := w.e.Checks(); c != nil {
		for _, f := range w.e.Findings() {
			put(f)
		}
		put(c.TrustFile(g.Now))
	}
	put(fmt.Sprintf("now %v, %d entities", g.Now, len(g.Entities)))
	w.files += len(files)
	w.rounds = append(w.rounds, round{sha256.Sum256([]byte(fmt.Sprint(files))), files})
}

// builtIn are the objects that both engines share, which must be the same.
func builtIn(l *fusion.Learned, libs fusion.Libraries) snap.Options {
	x := []any{l, l.Gate}
	for _, lib := range libs.Sets {
		x = append(x, lib)
	}
	return snap.Options{External: x}
}

func firstDifference(a, b []string) string {
	for i := range max(len(a), len(b)) {
		if i >= len(a) || i >= len(b) {
			return fmt.Sprintf("%d files against %d", len(a), len(b))
		}
		if a[i] != b[i] {
			n, k := min(len(a[i]), len(b[i])), 0
			for k < n && a[i][k] == b[i][k] {
				k++
			}
			from := max(0, k-200)
			return fmt.Sprintf("file %d, from byte %d:\n  without a stop: %s\n  with stops:     %s", i, k, cut(a[i][from:], 400), cut(b[i][from:], 400))
		}
	}
	return "the same files"
}

func cut(s string, n int) string {
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}
