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

// With S3 at hand: the fusion reads what sensors and tracker wrote, writes only
// under its own prefix, and leaves the same files if it is stopped halfway.
func TestRunOnS3(t *testing.T) {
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
	root := fmt.Sprintf("runs/fusion-test-%d", time.Now().UnixNano())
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
			b, err := store.Get(ctx, f.Key)
			if err != nil {
				t.Fatal(err)
			}
			o[strings.TrimPrefix(f.Key, root+prefix)] = string(b)
		}
		return o
	}
	// trusted is what the runs share of their settings on trust.
	trusted := func(o Options) Options {
		o.Config.Trust, o.TrustState, o.TrustFresh = true, root+"/trust-state.json", true
		return o
	}
	with := func(o Options) Options { return o }
	fuse := func(to string, until func(Progress) bool) {
		c, cancel := context.WithTimeout(ctx, 90*time.Second)
		defer cancel()
		go func() {
			for c.Err() == nil {
				var p Progress
				if b, err := store.Get(c, root+to+"/fusion.json"); err == nil && json.Unmarshal(b, &p) == nil && until(p) {
					cancel()
				}
				time.Sleep(100 * time.Millisecond)
			}
		}()
		o := Options{In: root + "/in", Tracks: root + "/out", Out: root + to, Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(),
			Model: fusion.Trained(), Libs: fusion.Physics()}
		if err := Run(c, store, with(o)); !errors.Is(err, context.Canceled) {
			t.Fatal("it ended with", err)
		}
	}
	before := len(read("/in")) + len(read("/out"))
	total := before
	all := func(p Progress) bool { return p.Files >= total && p.Idle }
	fuse("/a", all)
	fuse("/b", func(p Progress) bool { return p.Files >= total/3 })
	fuse("/b", all)
	a, b := read("/a"), read("/b")
	records, flags := 0, 0
	for k, v := range a {
		if strings.HasPrefix(k, "/entities/") {
			records++
		}
		if strings.HasPrefix(k, "/flags/") {
			flags++
		}
		if k != "/fusion.json" && b[k] != v {
			t.Errorf("%s differs after a restart", k)
		}
	}
	if len(a) != len(b) {
		t.Errorf("%d files in one go, %d after a restart", len(a), len(b))
	}
	if records < 100 || flags < 10 {
		t.Errorf("only %d records and %d files of flags", records, flags)
	}
	// With trust in the feeds, too, a restart comes to the same, and what was
	// learned is kept for the next run.
	with = trusted
	fuse("/c", all)
	fuse("/d", func(p Progress) bool { return p.Files >= total/2 })
	fuse("/d", all)
	c, d := read("/c"), read("/d")
	findings := 0
	for k, v := range c {
		if strings.HasPrefix(k, "/consistency/") {
			findings++
		}
		if k != "/fusion.json" && d[k] != v {
			t.Errorf("with trust, %s differs after a restart", k)
		}
	}
	if len(c) != len(d) {
		t.Errorf("with trust, %d files in one go, %d after a restart", len(c), len(d))
	}
	var tf feed.TrustFile
	if err := json.Unmarshal([]byte(c["/trust.json"]), &tf); err != nil || len(tf.Feeds) < 4 {
		t.Errorf("trust.json: %v, %+v", err, tf.Feeds)
	}
	t.Logf("%d findings", findings)
	with = func(o Options) Options {
		o = trusted(o)
		o.TrustFresh = false
		return o
	}
	fuse("/e", all)
	if b := read("/e")["/trust-before.json"]; !strings.Contains(b, "self_reports/") {
		t.Error("the next run does not start from what was learned:", b[:min(len(b), 100)])
	}
	with = func(o Options) Options { return o }

	// Other settings must not remove or mix what was believed before.
	other := fusion.Trained()
	other.Join = 0
	o := Options{In: root + "/in", Tracks: root + "/out", Out: root + "/a", Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(), Model: other, Libs: fusion.Physics()}
	if err := Run(ctx, store, o); !errors.Is(err, ErrOther) {
		t.Error("with another model it ended with", err)
	}
	if err := store.Remove(ctx, root+"/a/fusion.json"); err != nil {
		t.Fatal(err)
	}
	if err := Run(ctx, store, o); !errors.Is(err, ErrOther) {
		t.Error("without fusion.json it ended with", err)
	}
	if n := len(read("/a")); n != len(a)-1 {
		t.Errorf("of %d earlier results %d are left", len(a)-1, n)
	}
	if n := len(read("/in")) + len(read("/out")); n != before {
		t.Errorf("the folders of others went from %d to %d files", before, n)
	}
}
