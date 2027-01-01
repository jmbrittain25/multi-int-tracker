package mht

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// busy is a scene where tracks cross, start and end, with late files.
func busy(seed uint64) *scene {
	s := newScene(seed)
	s.delay = func() float64 {
		if s.r.Float64() < 0.05 {
			return 10 + 20*s.r.Float64() // held up on the way
		}
		return 3 + s.r.Float64()
	}
	xs := append(ships(30, s), crossings(s, 20, "ground", 15, 0.4, 600, 240)...)
	s.play(xs, 0, 5400, 120, 0.8)
	order(s.items)
	return s
}

func encode(t *testing.T, ps []feedtracker.Point) []string {
	var o []string
	for _, p := range ps {
		b, err := json.Marshal(p)
		if err != nil {
			t.Fatal(err)
		}
		o = append(o, string(b))
	}
	return o
}

// The same files give the same points, whatever the order of files that
// became available at the same moment.
func TestSameFilesSamePoints(t *testing.T) {
	s := busy(4)
	a := encode(t, run(mhtOf(t, Config{}), s.items))
	b := encode(t, run(mhtOf(t, Config{}), s.items))
	if !slices.Equal(a, b) {
		t.Fatal("two runs differ")
	}
	// Shuffle files within each moment of availability.
	items := slices.Clone(s.items)
	r := rand.New(rand.NewPCG(9, 9))
	for i := 0; i < len(items); {
		j := i
		for j < len(items) && items[j].(*feed.Detection).Available.Equal(items[i].(*feed.Detection).Available) {
			j++
		}
		r.Shuffle(j-i, func(x, y int) { items[i+x], items[i+y] = items[i+y], items[i+x] })
		i = j
	}
	moved := 0
	for i := range items {
		if items[i] != s.items[i] {
			moved++
		}
	}
	c := encode(t, run(mhtOf(t, Config{}), items))
	if !slices.Equal(a, c) {
		t.Errorf("another order within a moment (%d files moved) gives other points", moved)
	}
	tr := mhtOf(t, Config{})
	final(t, run(tr, s.items))
	t.Logf("%d points, %d files moved, late %d, withdrawn %d", len(a), moved, tr.Stats.Late, tr.Stats.Withdrawn)
	if tr.Stats.Late == 0 || tr.Stats.Withdrawn == 0 {
		t.Errorf("the scene should have late files and changes of mind")
	}
}

// With S3 at hand: a tracker that is stopped halfway and started again leaves
// the same files as one that ran through.
func TestRestartOnS3(t *testing.T) {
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
	root := fmt.Sprintf("runs/mht-test-%d", time.Now().UnixNano())
	defer store.RemoveAll(context.WithoutCancel(ctx), root+"/")
	s := busy(5)
	write := func(items []any) {
		pub := feed.NewPublisher(store, root+"/in")
		for _, v := range items {
			d := v.(*feed.Detection)
			if err := pub.Put(ctx, d.Header, "json", func() ([]byte, error) { return json.Marshal(d) }); err != nil {
				t.Fatal(err)
			}
		}
		if err := pub.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	read := func(out string) map[string]string {
		list, err := store.List(ctx, root+out+"/tracks/")
		if err != nil {
			t.Fatal(err)
		}
		o := map[string]string{}
		for _, f := range list {
			b, err := store.Get(ctx, f.Key)
			if err != nil {
				t.Fatal(err)
			}
			o[strings.TrimPrefix(f.Key, root+out)] = string(b)
		}
		return o
	}
	c := Config{}
	// track runs until tracker.json counts the files. At the end, it also waits
	// for the runner to give up on more files (10 s) and publish the rest, as the
	// moment a run is stopped otherwise decides whether the last look is out.
	track := func(out string, files int, end bool) {
		cc, cancel := context.WithTimeout(ctx, 90*time.Second)
		defer cancel()
		go func() {
			for cc.Err() == nil {
				var p struct{ Files int }
				if b, err := store.Get(cc, root+out+"/tracker.json"); err == nil && json.Unmarshal(b, &p) == nil && p.Files >= files {
					if end {
						time.Sleep(15 * time.Second)
					}
					cancel()
				}
				time.Sleep(100 * time.Millisecond)
			}
		}()
		err := feedtracker.RunWith(cc, store, root+"/in", root+out, []string{feed.MTI}, c.String(), func() feedtracker.Engine { return mhtOf(t, c) })
		if err != context.Canceled {
			t.Fatal(err)
		}
	}
	half := len(s.items) / 2
	write(s.items[:half])
	track("/a", half, false)
	write(s.items[half:])
	track("/a", len(s.items), true)
	track("/b", len(s.items), true)
	a, b := read("/a"), read("/b")
	if len(a) != len(b) || len(a) < 100 {
		t.Errorf("%d and %d files", len(a), len(b))
	}
	withdrawn := 0
	for k, v := range b {
		if a[k] != v {
			t.Fatalf("%s differs:\n%s\n%s", k, a[k], v)
		}
		if strings.Contains(v, `"withdrawn"`) {
			withdrawn++
		}
	}
	t.Logf("%d files, %d with withdrawn", len(a), withdrawn)
	// Other settings must not continue what is there.
	c.Hypotheses = 3
	if err := feedtracker.RunWith(ctx, store, root+"/in", root+"/b", []string{feed.MTI}, c.String(), func() feedtracker.Engine { return mhtOf(t, c) }); err == nil || err == context.Canceled {
		t.Errorf("tracks of other settings were replaced: %v", err)
	}
}
