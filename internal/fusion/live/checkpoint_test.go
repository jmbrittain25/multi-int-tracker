package live

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// With S3 at hand: a fusion that is stopped goes on from its newest checkpoint,
// not from the first file, and leaves exactly the files of one that never
// stopped.
func TestCheckpointsOnS3(t *testing.T) {
	if os.Getenv("S3_ENDPOINT") == "" {
		t.Skip("S3_ENDPOINT is not set")
	}
	ctx := t.Context()
	store, err := objstore.Open(objstore.FromEnv())
	if err == nil {
		err = store.EnsureBucket(ctx)
	}
	if err != nil {
		t.Fatal(err)
	}
	root := fmt.Sprintf("runs/scale-test-%d", time.Now().UnixNano())
	defer store.RemoveAll(context.WithoutCancel(ctx), root+"/")
	rec, err := lab.Load("../lab/testdata/levant.gob.zst", 25*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	in, out := feed.NewPublisher(store, root+"/in"), feed.NewPublisher(store, root+"/out")
	put := func(p *feed.Publisher, h feed.Header, v any) {
		if err := p.Put(ctx, h, "json", func() ([]byte, error) { return json.Marshal(v) }); err != nil {
			t.Fatal(err)
		}
	}
	for i := range rec.Items {
		put(in, *rec.Items[i].Header(), rec.Items[i].Value())
	}
	for _, p := range rec.Kinematic() {
		put(out, feed.Header{ID: p.File, Feed: feed.Tracks, Available: time.UnixMilli(p.Issued)}, &p.TrackPoint)
	}
	for _, p := range []*feed.Publisher{in, out} {
		if err := p.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	read := func(prefix string) map[string]string {
		list, err := store.List(ctx, root+prefix+"/")
		if err != nil {
			t.Fatal(err)
		}
		o := map[string]string{}
		for _, f := range list {
			if strings.Contains(f.Key, "/"+Checkpoints+"/") {
				o["checkpoint"] += "+"
				continue
			}
			b, err := store.Get(ctx, f.Key)
			if err != nil {
				t.Fatal(err)
			}
			o[strings.TrimPrefix(f.Key, root+prefix)] = string(b)
		}
		return o
	}
	total := len(read("/in")) + len(read("/out"))
	// A run ends when it has taken stop files, or with stop 0 when it has
	// taken all and is idle.
	fuse := func(to string, every, stop int) {
		c, cancel := context.WithTimeout(ctx, 10*time.Minute)
		defer cancel()
		onFile = func(n int) {
			if stop > 0 && n >= stop {
				cancel()
			}
		}
		defer func() { onFile = nil }()
		go func() {
			for c.Err() == nil && stop == 0 {
				var p Progress
				if b, err := store.Get(c, root+to+"/fusion.json"); err == nil && json.Unmarshal(b, &p) == nil && p.Files >= total && p.Idle {
					cancel()
				}
				time.Sleep(50 * time.Millisecond)
			}
		}()
		o := Options{In: root + "/in", Tracks: root + "/out", Out: root + to, Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(),
			Model: fusion.Trained(), Libs: fusion.Physics(), CheckpointEvery: every, CheckpointKeep: 2}
		o.Config.Trust, o.TrustState, o.TrustFresh = true, root+"/trust-state.json", true
		if err := Run(c, store, o); !errors.Is(err, context.Canceled) {
			t.Fatal("it ended with", err)
		}
	}
	fuse("/a", 0, 0)
	var from []string
	onRestore = func(key string) { from = append(from, key) }
	defer func() { onRestore = nil }()
	fuse("/b", 1, total/2)
	if len(read("/b")["checkpoint"]) != 2 {
		t.Errorf("%d checkpoints are kept, not 2", len(read("/b")["checkpoint"]))
	}
	fuse("/b", 1, 3*total/4)
	fuse("/b", 1, 0)
	if len(from) != 2 {
		t.Fatalf("the runs went on from %v", from)
	}
	t.Logf("went on from %v", from)
	a, b := read("/a"), read("/b")
	for k, v := range a {
		if k != "/fusion.json" && b[k] != v {
			t.Errorf("%s differs after restarts from checkpoints", k)
		}
	}
	delete(b, "checkpoint")
	if len(a) != len(b) {
		t.Errorf("%d files in one go, %d after restarts", len(a), len(b))
	}
	var pa, pb Progress
	json.Unmarshal([]byte(a["/fusion.json"]), &pa)
	json.Unmarshal([]byte(b["/fusion.json"]), &pb)
	pa.Idle, pb.Idle = false, false
	if pa != pb {
		t.Errorf("the progress differs:\n%+v\n%+v", pa, pb)
	}
}
