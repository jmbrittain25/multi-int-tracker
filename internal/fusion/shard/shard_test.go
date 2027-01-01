package shard

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/live"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/region"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

func store(t *testing.T) *objstore.Store {
	if os.Getenv("S3_ENDPOINT") == "" {
		t.Skip("S3_ENDPOINT is not set")
	}
	s, err := objstore.Open(objstore.FromEnv())
	if err == nil {
		err = s.EnsureBucket(t.Context())
	}
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// With S3 at hand: a lease has one owner at a time, and goes to another only
// once it is given up or has run out.
func TestLease(t *testing.T) {
	s := store(t)
	ctx := t.Context()
	b, err := newBucket(s.Config)
	if err != nil {
		t.Fatal(err)
	}
	key := fmt.Sprintf("runs/scale-test-lease-%d.json", time.Now().UnixNano())
	defer s.Remove(context.WithoutCancel(ctx), key)
	a, err := b.acquire(ctx, key, "c0-0", "a", time.Second)
	if err != nil || a == nil || a.Token != 1 {
		t.Fatalf("a takes a free lease: %+v %v", a, err)
	}
	if x, err := b.acquire(ctx, key, "c0-0", "b", time.Second); err != nil || x != nil {
		t.Fatalf("b takes a lease that a holds: %+v %v", x, err)
	}
	if err := b.renew(ctx, key, a, time.Second); err != nil {
		t.Fatal("a renews:", err)
	}
	time.Sleep(1100 * time.Millisecond)
	x, err := b.acquire(ctx, key, "c0-0", "b", time.Second)
	if err != nil || x == nil || x.Token != 2 {
		t.Fatalf("b takes a lease that ran out: %+v %v", x, err)
	}
	if err := b.renew(ctx, key, a, time.Second); err != errChanged {
		t.Fatal("a renews a lease that is b's now:", err)
	}
	if err := b.release(ctx, key, x); err != nil {
		t.Fatal(err)
	}
	if y, err := b.acquire(ctx, key, "c0-0", "a", time.Second); err != nil || y == nil || y.Token != 3 {
		t.Fatalf("a takes a lease that b gave up: %+v %v", y, err)
	}
}

// With S3 at hand: two replicas that share four cells, one of which comes
// later and takes over cells halfway, write exactly what one replica alone
// writes.
func TestReplicasOnS3(t *testing.T) {
	s := store(t)
	ctx := t.Context()
	root := fmt.Sprintf("runs/scale-test-%d", time.Now().UnixNano())
	defer s.RemoveAll(context.WithoutCancel(ctx), root+"/")
	rec, err := lab.Load("../lab/testdata/levant.gob.zst", 25*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	in, out := feed.NewPublisher(s, root+"/in"), feed.NewPublisher(s, root+"/out")
	put := func(p *feed.Publisher, h feed.Header, v any) {
		if err := p.Put(ctx, h, "json", func() ([]byte, error) { return json.Marshal(v) }); err != nil {
			t.Fatal(err)
		}
	}
	total := 0
	for i := range rec.Items {
		put(in, *rec.Items[i].Header(), rec.Items[i].Value())
		total++
	}
	for _, p := range rec.Kinematic() {
		put(out, feed.Header{ID: p.File, Feed: feed.Tracks, Available: time.UnixMilli(p.Issued)}, &p.TrackPoint)
		total++
	}
	for _, p := range []*feed.Publisher{in, out} {
		if err := p.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	g := region.Grid{Box: [4]float64{30, 30, 37, 37}, NX: 2, NY: 2, Band: 0.5}
	opts := func(to, name string) Options {
		o := live.Options{In: root + "/in", Tracks: root + "/out", Out: root + to, Feeds: feedtracker.Feeds, Config: fusion.DefaultConfig(),
			Model: fusion.Trained(), Libs: fusion.Physics(), CheckpointEvery: 1, CheckpointKeep: 2}
		o.Config.Trust, o.TrustState, o.TrustFresh = true, root+to+"-trust.json", true
		return Options{Live: o, Grid: g, Replica: name, Beat: 300 * time.Millisecond, TTL: 3 * time.Second}
	}
	// progress of each cell, by name.
	progress := func(to string) map[string]live.Progress {
		o := map[string]live.Progress{}
		for k := range g.Len() {
			var p live.Progress
			if b, err := s.Get(ctx, root+to+"/shards/"+g.Name(k)+"/fusion.json"); err == nil && json.Unmarshal(b, &p) == nil {
				o[g.Name(k)] = p
			}
		}
		return o
	}
	done := func(to string) bool {
		ps := progress(to)
		for _, p := range ps {
			if p.Files < total || !p.Idle {
				return false
			}
		}
		return len(ps) == g.Len()
	}
	run := func(c context.Context, o Options, wg *sync.WaitGroup) {
		r, err := New(s, o)
		if err != nil {
			t.Error(err)
			return
		}
		wg.Go(func() { r.Run(c) })
	}
	wait := func(what string, until func() bool) {
		for end := time.Now().Add(10 * time.Minute); !until(); time.Sleep(200 * time.Millisecond) {
			if time.Now().After(end) {
				t.Fatal("waited too long for", what)
			}
		}
	}
	// One alone.
	c, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	run(c, opts("/a", "solo"), &wg)
	wait("one replica", func() bool { return done("/a") })
	cancel()
	wg.Wait()
	// Two, the second from halfway.
	c, cancel = context.WithCancel(ctx)
	run(c, opts("/b", "one"), &wg)
	wait("half", func() bool {
		for _, p := range progress("/b") {
			if p.Files >= total/2 {
				return true
			}
		}
		return false
	})
	run(c, opts("/b", "two"), &wg)
	wait("two replicas", func() bool { return done("/b") })
	cancel()
	wg.Wait()

	read := func(to string) map[string]string {
		list, err := s.List(ctx, root+to+"/")
		if err != nil {
			t.Fatal(err)
		}
		o := map[string]string{}
		for _, f := range list {
			k := strings.TrimPrefix(f.Key, root+to)
			if strings.HasPrefix(k, "/shards/") {
				continue
			}
			b, err := s.Get(ctx, f.Key)
			if err != nil {
				t.Fatal(err)
			}
			o[k] = string(b)
		}
		return o
	}
	a, b := read("/a"), read("/b")
	for k, v := range a {
		if b[k] != v {
			t.Errorf("%s differs with two replicas", k)
		}
	}
	if len(a) != len(b) || len(a) < 200 {
		t.Errorf("%d files with one replica, %d with two", len(a), len(b))
	}
	// Each cell went from one to the other at most once, and both had some.
	owners := map[string]bool{}
	for k := range g.Len() {
		raw, err := s.Get(ctx, root+"/b/shards/leases/"+g.Name(k)+".json")
		if err != nil {
			t.Fatal(err)
		}
		var l Lease
		json.Unmarshal(raw, &l)
		t.Logf("%s: token %d", g.Name(k), l.Token)
		if l.Token > 2 {
			t.Errorf("%s changed hands %d times", g.Name(k), l.Token-1)
		}
	}
	list, _ := s.List(ctx, root+"/b/shards/")
	for _, f := range list {
		if strings.Contains(f.Key, "/checkpoints/") {
			owners[strings.Split(strings.TrimPrefix(f.Key, root+"/b/shards/"), "/")[0]] = true
		}
	}
	t.Logf("%d files the same; cells with checkpoints: %v", len(a), owners)
}
