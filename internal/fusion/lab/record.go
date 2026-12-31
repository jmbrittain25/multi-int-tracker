// Package lab turns finished runs of multi-int-sim into recordings of one compact
// file and replays them, to develop and measure the fusion without S3 in between. The files that the
// fusion sees are the same; the truth beside them is for scoring and for
// training only.
package lab

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/klauspost/compress/zstd"
	"github.com/parquet-go/parquet-go"
	"golang.org/x/sync/errgroup"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Item is one file of any measurement feed but the raw images, in order of delivery. One of
// the pointers is set.
type Item struct {
	Detection  *feed.Detection
	Signal     *feed.Signal
	Classified *feed.Classified
	Report     *feed.Report
	Entities   []string // the truth: who it came from
	Note       string
}

func (it *Item) Header() *feed.Header {
	switch {
	case it.Detection != nil:
		return &it.Detection.Header
	case it.Signal != nil:
		return &it.Signal.Header
	case it.Classified != nil:
		return &it.Classified.Header
	}
	return &it.Report.Header
}

// Value is the decoded file, as feed.Decode gives it.
func (it *Item) Value() any {
	switch {
	case it.Detection != nil:
		return it.Detection
	case it.Signal != nil:
		return it.Signal
	case it.Classified != nil:
		return it.Classified
	}
	return it.Report
}

// Being is one true entity.
type Being struct {
	ID, Class, Persona, Address string
	Length, Width, Height       float64
	// States are one a minute from the start on.
	States []State
}

type State struct {
	Lon, Lat   float64
	Alt        float32
	VE, VN, VU float32
	Domain     uint8
	Away       bool // outside the region: nothing else here is known
}

// Recording is one simulated run.
type Recording struct {
	Start, End time.Time
	Items      []Item
	Beings     map[string]*Being
	// What was made false on purpose, if anything.
	Lies    []feed.Lie
	Offsets []feed.SensorOffset
}

type head struct {
	Start, End time.Time
	Items      int
	Lies       []feed.Lie
	Offsets    []feed.SensorOffset
}

// FromRun reads a finished run of the simulator from S3, with its truth. What
// arrives only after the end is not in it, nor are raw images. say, if not nil,
// hears of the progress.
func FromRun(ctx context.Context, s *objstore.Store, run string, say func(read, of int)) (*Recording, error) {
	run = strings.Trim(run, "/")
	clock, err := feed.ReadClock(ctx, s, run)
	if err != nil {
		return nil, fmt.Errorf("%s is not a run: %w", run, err)
	}
	if clock.State != "done" {
		return nil, fmt.Errorf("%s is not finished yet: it is %s, at %s", run, clock.State, clock.Now.Format(time.RFC3339))
	}
	rec := &Recording{Start: clock.Start, End: clock.End, Beings: map[string]*Being{}}
	if err := rec.beings(ctx, s, run); err != nil {
		return nil, err
	}
	for _, x := range []struct {
		name string
		into any
	}{{"lies.json", &rec.Lies}, {"offsets.json", &rec.Offsets}} {
		b, err := s.Get(ctx, run+"/"+feed.Truth+"/"+x.name)
		if objstore.IsMissing(err) {
			continue
		}
		if err == nil {
			err = json.Unmarshal(b, x.into)
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", x.name, err)
		}
	}
	type link struct {
		entities []string
		note     string
	}
	links := map[string]*link{}
	if err := each(ctx, s, run+"/"+feed.Truth+"/links/", func(l *feed.LinkRow) {
		k := links[l.ID]
		if k == nil {
			k = &link{note: l.Note}
			links[l.ID] = k
		}
		if l.Entity != "" {
			k.entities = append(k.entities, l.Entity)
		}
	}); err != nil {
		return nil, err
	}
	var files []feed.File
	for _, f := range feed.Measurements {
		if f == feed.Imagery {
			continue
		}
		in := run + "/" + feed.In
		list, err := s.List(ctx, in+"/"+f+"/")
		if err != nil {
			return nil, err
		}
		for _, o := range list {
			k, err := feed.ParseKey(in, o.Key)
			if err != nil {
				return nil, err
			}
			if k.Available.Before(clock.End) {
				files = append(files, k)
			}
		}
	}
	rec.Items = make([]Item, len(files))
	const batch = 5000
	for from := 0; from < len(files); from += batch {
		g, gctx := errgroup.WithContext(ctx)
		g.SetLimit(32)
		for i := from; i < min(from+batch, len(files)); i++ {
			g.Go(func() error {
				f := &files[i]
				b, err := s.Get(gctx, f.Key)
				if err != nil {
					return err
				}
				l := links[f.ID]
				if l == nil {
					return fmt.Errorf("the truth does not know %s", f.Key)
				}
				rec.Items[i], err = decode(f.Feed, b)
				rec.Items[i].Entities, rec.Items[i].Note = l.entities, l.note
				return err
			})
		}
		if err := g.Wait(); err != nil {
			return nil, err
		}
		if say != nil {
			say(min(from+batch, len(files)), len(files))
		}
	}
	slices.SortStableFunc(rec.Items, func(a, b Item) int {
		x, y := a.Header(), b.Header()
		return cmp.Or(x.Available.Compare(y.Available), strings.Compare(x.ID, y.ID))
	})
	return rec, nil
}

// beings reads the true entities and where they were in each minute.
func (r *Recording) beings(ctx context.Context, s *objstore.Store, run string) error {
	b, err := s.Get(ctx, run+"/"+feed.Truth+"/entities.json")
	if err != nil {
		return err
	}
	var es []feed.Entry
	if err := json.Unmarshal(b, &es); err != nil {
		return err
	}
	minutes := int((r.End.Sub(r.Start) + time.Minute - 1) / time.Minute)
	for _, e := range es {
		b := &Being{ID: e.ID, Class: e.Class, Persona: e.Persona, Address: e.Address, Length: e.Length, Width: e.Width, Height: e.Height, States: make([]State, minutes)}
		for i := range b.States { // the truth has no rows for who is outside the region
			b.States[i] = State{Domain: uint8(wire.ParseKind(e.Kind)), Away: true}
		}
		r.Beings[e.ID] = b
	}
	return each(ctx, s, run+"/"+feed.Truth+"/states/", func(t *feed.StateRow) {
		since := time.UnixMilli(t.T).Sub(r.Start)
		if b := r.Beings[t.Object]; b != nil && since%time.Minute == 0 && since >= 0 && int(since/time.Minute) < minutes {
			b.States[since/time.Minute] = State{t.Lon, t.Lat, t.Alt, t.VE, t.VN, t.VU, uint8(wire.ParseKind(t.Kind)), false}
		}
	})
}

// each hands over the rows of every Parquet file under a prefix, in order.
func each[T any](ctx context.Context, s *objstore.Store, prefix string, f func(*T)) error {
	list, err := s.List(ctx, prefix)
	if err != nil {
		return err
	}
	for _, o := range list {
		b, err := s.Get(ctx, o.Key)
		if err != nil {
			return err
		}
		rows, err := parquet.Read[T](bytes.NewReader(b), int64(len(b)))
		if err != nil {
			return fmt.Errorf("%s: %w", o.Key, err)
		}
		for i := range rows {
			f(&rows[i])
		}
	}
	return nil
}

func decode(name string, b []byte) (o Item, err error) {
	v, err := feed.Decode(name, b)
	switch v := v.(type) {
	case *feed.Detection:
		v.HRR.Profile = append(make([]float32, 0, len(v.HRR.Profile)), v.HRR.Profile...) // without room to grow
		o.Detection = v
	case *feed.Signal:
		o.Signal = v
	case *feed.Classified:
		o.Classified = v
	case *feed.Report:
		o.Report = v
	}
	return o, err
}

// Save writes a recording to a file.
func (r *Recording) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	z, err := zstd.NewWriter(f, zstd.WithEncoderLevel(zstd.SpeedFastest))
	if err != nil {
		return err
	}
	g := gob.NewEncoder(z)
	err = errors.Join(g.Encode(head{r.Start, r.End, len(r.Items), r.Lies, r.Offsets}), g.Encode(r.Beings))
	for i := range r.Items {
		if err == nil {
			err = g.Encode(&r.Items[i])
		}
	}
	return errors.Join(err, z.Close(), f.Close())
}

// Box is an area by west, south, east and north.
type Box [4]float64

func (b *Box) holds(it *Item) bool {
	var p feed.Position
	switch {
	case it.Detection != nil:
		p = it.Detection.Position
	case it.Classified != nil:
		p = it.Classified.Position
	case it.Report != nil:
		p = it.Report.Position
	default:
		return false // signals often have no place
	}
	return p.Lon >= b[0] && p.Lon < b[2] && p.Lat >= b[1] && p.Lat < b[3]
}

// Load reads a recording, or only its first part if part is not zero.
func Load(path string, part time.Duration) (*Recording, error) { return LoadBox(path, part, nil) }

// LoadBox keeps only what was measured in a box, if it is not nil, so that long
// recordings fit into memory. Signals are left out then.
func LoadBox(path string, part time.Duration, box *Box) (*Recording, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	z, err := zstd.NewReader(bufio.NewReaderSize(f, 1<<20))
	if err != nil {
		return nil, err
	}
	defer z.Close()
	g := gob.NewDecoder(io.Reader(z))
	var h head
	r := &Recording{}
	if err := errors.Join(g.Decode(&h), g.Decode(&r.Beings)); err != nil {
		return nil, err
	}
	r.Start, r.End, r.Lies, r.Offsets = h.Start, h.End, h.Lies, h.Offsets
	if part > 0 && h.Start.Add(part).Before(h.End) {
		r.End = h.Start.Add(part)
	}
	for range h.Items {
		var it Item
		if err := g.Decode(&it); err != nil {
			return nil, err
		}
		if !it.Header().Available.Before(r.End) && r.End.Before(h.End) {
			break
		}
		if box == nil || box.holds(&it) {
			r.Items = append(r.Items, it)
		}
	}
	return r, nil
}
