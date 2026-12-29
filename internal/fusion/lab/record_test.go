package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// With S3 at hand: a run that is laid out as the simulator does it, read back,
// is the recording that it was made from.
func TestFromRun(t *testing.T) {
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
	want, err := Load("testdata/levant.gob.zst", 5*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	run := fmt.Sprintf("runs/record-test-%d", time.Now().UnixNano())
	defer s.RemoveAll(context.WithoutCancel(ctx), run+"/")
	pub := feed.NewPublisher(s, run+"/in")
	links, states := objstore.NewFile[feed.LinkRow](), objstore.NewFile[feed.StateRow]()
	for i := range want.Items {
		it := &want.Items[i]
		h := *it.Header()
		if err := pub.Put(ctx, h, "json", func() ([]byte, error) { return json.Marshal(it.Value()) }); err != nil {
			t.Fatal(err)
		}
		who := it.Entities
		if len(who) == 0 {
			who = []string{""}
		}
		for _, e := range who {
			links.Write([]feed.LinkRow{{ID: h.ID, Feed: h.Feed, Entity: e, Note: it.Note}})
		}
	}
	if err := pub.Flush(); err != nil {
		t.Fatal(err)
	}
	var es []feed.Entry
	for _, id := range slices.Sorted(maps.Keys(want.Beings)) {
		b := want.Beings[id]
		b.States = b.States[:5]
		away := State{Domain: b.States[0].Domain, Away: true}
		es = append(es, feed.Entry{ID: id, Class: b.Class, Kind: wire.Kind(away.Domain).String(), Persona: b.Persona, Address: b.Address, Length: b.Length, Width: b.Width, Height: b.Height})
		for i, x := range b.States {
			if x.Away {
				b.States[i] = away
				continue
			}
			states.Write([]feed.StateRow{{Object: id, Kind: wire.Kind(x.Domain).String(), T: want.Start.Add(time.Duration(i) * time.Minute).UnixMilli(),
				Lon: x.Lon, Lat: x.Lat, Alt: x.Alt, VE: x.VE, VN: x.VN, VU: x.VU}})
		}
	}
	b, _ := json.Marshal(es)
	clock := feed.Clock{Run: run, Start: want.Start, End: want.End, Now: want.Start, Published: want.Start, State: "running"}
	for _, err := range []error{s.Put(ctx, run+"/truth/entities.json", b), links.Save(ctx, s, run+"/truth/links/a.parquet"),
		states.Save(ctx, s, run+"/truth/states/a.parquet"), feed.WriteClock(ctx, s, run, clock)} {
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, err := FromRun(ctx, s, run, nil); err == nil {
		t.Error("recorded a run that is still going on")
	}
	clock.State = "done"
	if err := feed.WriteClock(ctx, s, run, clock); err != nil {
		t.Fatal(err)
	}
	got, err := FromRun(ctx, s, run, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(want.Items) < 100 || len(got.Items) != len(want.Items) || !got.Start.Equal(want.Start) || !got.End.Equal(want.End) {
		t.Fatalf("%d items, not %d", len(got.Items), len(want.Items))
	}
	for i := range got.Items {
		a, b := &got.Items[i], &want.Items[i]
		if a.Header().ID != b.Header().ID || a.Note != b.Note || !slices.Equal(a.Entities, b.Entities) || !reflect.DeepEqual(a.Value(), b.Value()) {
			t.Fatalf("item %d differs:\n%+v\n%+v", i, a, b)
		}
	}
	for id, b := range want.Beings {
		if !reflect.DeepEqual(got.Beings[id], b) {
			t.Fatalf("%s differs:\n%+v\n%+v", id, got.Beings[id], b)
		}
	}
}
