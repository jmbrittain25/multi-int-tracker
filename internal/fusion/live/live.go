// Package live runs the fusion beside a tracker: it watches the folder that the
// sensors write to and the one that the tracker writes to, and writes what it
// finds under a prefix of its own. It never writes where the others do.
//
//	<out>/tracks/...    newest state of each entity, in the format of track files
//	<out>/entities/...  every version of what the memory holds of an entity
//	<out>/flags/...     for each detection, how likely it is a false alarm
//	<out>/memory/       the newest version of each entity
//	<out>/fusion.json   how far it is
//	<out>/library.json  what the library of radar signatures in use says of itself
//
// With Teach also:
//
//	<out>/library-looks.gob  the looks at entities that said what they are,
//	                         which fusion library -teach makes the next library of
//
// With trust in the feeds (Config.Trust) also:
//
//	<out>/consistency/...     what the checks concluded, such as a source that
//	                          says it is where radar sees nothing
//	<out>/trust.json          how far each feed and source is trusted now
//	<out>/trust-before.json   what was trusted when this run began
package live

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"slices"
	"strings"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// Folders under the output prefix.
const (
	Entities    = "entities"
	Flags       = "flags"
	Memory      = "memory"
	Consistency = "consistency"
)

const (
	version   = 3 // of the results: raise it when the same input gives others
	pollEvery = 500 * time.Millisecond
	settle    = 3 * time.Second  // real time after which a file has no late neighbours
	patience  = 20 * time.Second // real time to wait for a tracker that is behind
	quiet     = 10 * time.Second
	chunk     = 1000
)

// Options of a run.
type Options struct {
	In     string // prefix of the measurements
	Tracks string // prefix of the tracker's output
	Out    string
	Feeds  []string
	Config fusion.Config
	Model  *fusion.Learned
	Libs   fusion.Libraries
	// TrustState is a key outside of this run's results where the trust that
	// was learned is kept, so that the next run starts from it; empty keeps
	// none. TrustFresh starts without what is kept there.
	TrustState string
	TrustFresh bool
	// SettingsState is the key where learned settings are kept for the next run;
	// empty keeps none. SettingsFresh starts without what is kept there.
	SettingsState string
	SettingsFresh bool
	// CheckpointEvery is how many rounds pass between two checkpoints; zero
	// writes none, and a restart reads every file again. CheckpointKeep is how
	// many are kept.
	CheckpointEvery int
	CheckpointKeep  int
	// Cell, if set, makes this the engine of one cell of the area, among
	// others that write to the same output prefix (package shard).
	Cell Region
	// Held, if set, says whether this run may still write: false once the lease
	// of its cell is lost. Checked before every checkpoint and progress.
	Held func() bool
	// Status, if set, hears how far the run is.
	Status *Status
	// Teach gathers looks at entities that say what they are, for the next
	// version of the library. The library in use does not change in a run.
	Teach bool
	// Settings, if set, are the settings of joining that the records name.
	Settings *fusion.Settings
}

// Looks is where a run keeps what it was taught, under its prefix.
const Looks = "library-looks.gob"

// teachEvery is how often, in real time, what was taught is kept.
const teachEvery = 10 * time.Minute

// Progress is fusion.json. Like the tracker, the fusion starts from the first
// file after a restart and comes to the same results; what is stored already is
// not written again.
type Progress struct {
	Version  int       `json:"version"`
	Input    string    `json:"input"`
	Tracks   string    `json:"tracks"`
	Model    string    `json:"model"` // sum of the learned numbers and settings
	First    string    `json:"first"`
	Until    time.Time `json:"until"`
	Files    int       `json:"files"`
	Points   int       `json:"track_points_read"`
	Entities int       `json:"entities"`
	Records  int       `json:"records"`
	Flagged  int       `json:"flagged"`
	Idle     bool      `json:"idle"` // everything is fused and nothing new comes
}

var errOver = errors.New("the run was started over")

// ErrOther says that the output prefix holds the results of something else. They
// are what was believed at the time, so the fusion never removes them.
var ErrOther = errors.New("earlier results are kept, so give another output prefix")

// Run works until ctx ends.
func Run(ctx context.Context, s *objstore.Store, o Options) error {
	if o.Out == o.In || o.Out == o.Tracks {
		return fmt.Errorf("the fusion needs an output prefix of its own, not %s", o.Out)
	}
	sum := []any{o.Model, o.Feeds, o.Config.Every, o.Config.Cut, o.Config.Draws, o.Config.Uses, o.Config.Seed, o.Config.Forget, o.Config.Settings, o.Libs.ID()}
	if o.Config.MultiLook != "" {
		sum = append(sum, o.Config.MultiLook, o.Config.PiecesOnly) // its weights are in the learned numbers
	}
	b, err := json.Marshal(sum)
	if err != nil {
		return err
	}
	for {
		r := &runner{Options: o, store: s, settings: b}
		err := r.run(ctx)
		if !errors.Is(err, errOver) {
			return err
		}
		slog.Info("fusing from the start", "why", err)
	}
}

// source is one of the two prefixes, with the files that wait for their turn.
type source struct {
	w       *feed.Watcher
	waiting []feed.File
	looks   []look
	ready   time.Time // everything up to here has been found
	news    time.Time // real time of the last find
}

type look struct {
	wall time.Time
	last time.Time
}

// poll looks for new files.
func (s *source) poll(ctx context.Context) (more bool) {
	files, more, err := s.w.Poll(ctx)
	if err != nil && ctx.Err() == nil {
		slog.Warn("looking for new files", "err", err)
	}
	if n := len(files); n > 0 {
		s.news = time.Now()
		s.waiting = append(s.waiting, files...)
		s.looks = append(s.looks, look{s.news, files[n-1].Available})
		// A minute is complete once a later one was found.
		if t := files[n-1].Available.Truncate(time.Minute).Add(-1); t.After(s.ready) {
			s.ready = t
		}
	}
	for len(s.looks) > 0 && time.Since(s.looks[0].wall) > settle {
		if s.looks[0].last.After(s.ready) {
			s.ready = s.looks[0].last
		}
		s.looks = s.looks[1:]
	}
	return more
}

type runner struct {
	Options
	settings []byte // that the results follow from, but for the trust of before
	// A round has changed what is trusted and it is not yet kept.
	learned bool
	tunedAt float64 // data time of the learned settings that were kept last
	model   string
	store   *objstore.Store
	was     Progress
	now     Progress
	saved   []byte
	savedAt time.Time
	taught  time.Time // when the looks were kept last
	seen    float64   // how many looks had been taught then
	pub     *feed.Publisher
	engine  *fusion.Engine
	flags   []fusion.Verdict
	minute  time.Time // of the flags
	err     error     // of a round
	ctx     context.Context
	memory  *errgroup.Group
	// Of checkpoints: what was taken lately, rounds, and where a restart from
	// one goes on.
	taken        []taken
	rounds       int
	checkpointed int
	from         time.Time
	skip         map[string]bool
	cpStats      CheckpointStats
	cells        *cellIDs // with Cell
}

// home is where the progress, checkpoints and trust of this run are kept: of
// a cell, its own folder.
func (r *runner) home() string {
	if r.Cell != nil {
		return r.Out + "/" + Shards + "/" + r.Cell.Name()
	}
	return r.Out
}

func (r *runner) key() string { return r.home() + "/fusion.json" }

func (r *runner) run(ctx context.Context) error {
	r.ctx = ctx
	b, err := r.store.Get(ctx, r.key())
	if err != nil && !objstore.IsMissing(err) {
		return err
	}
	resumed := err == nil
	if resumed {
		if err := json.Unmarshal(b, &r.was); err != nil {
			return fmt.Errorf("%s: %w", r.key(), err)
		}
	} else if err := r.empty(ctx); err != nil {
		return err
	}
	cfg := r.Config
	settings := r.settings
	if cfg.Trust {
		prior, err := r.prior(ctx, resumed)
		if err != nil {
			return err
		}
		if cfg.Before, err = readState(prior); err != nil {
			return err
		}
		settings = slices.Concat(settings, []byte("trust"), prior)
	}
	if cfg.Settings == nil || !cfg.Settings.Learn.Off {
		prior, err := r.tunedBefore(ctx, resumed)
		if err != nil {
			return err
		}
		if cfg.Tuned, err = readTuned(prior); err != nil {
			return err
		}
		settings = slices.Concat(settings, []byte("settings"), prior)
	}
	r.model = fmt.Sprintf("%x", sha256.Sum256(settings))[:12]
	if w := r.was; resumed && (w.Version != version || w.Input != r.In || w.Tracks != r.Tracks || w.Model != r.model) {
		return fmt.Errorf("%s has results of another version, input or model: %w", r.Out, ErrOther)
	}
	r.now = Progress{Version: version, Input: r.In, Tracks: r.Tracks, Model: r.model, Until: r.was.Until}
	r.pub = feed.NewPublisher(r.store, r.Out)
	r.memory = new(errgroup.Group)
	r.memory.SetLimit(16)
	cfg.Count = true
	cfg.Told = func() {
		r.rounds++
		r.tell()
	}
	restored := false
	if resumed {
		if restored, err = r.restore(ctx, cfg); err != nil {
			return err
		}
	}
	if !restored {
		r.engine = fusion.NewEngine(cfg, r.Model, r.Libs)
		if r.Cell != nil {
			r.cells = newCellIDs(r.Cell.Name())
			r.engine.IDs.Prefix = "E" + r.Cell.Name() + "-" // cells never give one ID twice
		}
		if r.Teach {
			r.engine.Teach(fusion.NewStudy(r.Libs))
		}
	}
	r.taught = time.Now()
	if info, err := json.MarshalIndent(r.Libs.Info, "", " "); err == nil {
		if err := r.store.Put(ctx, r.Out+"/library.json", info); err != nil {
			return err
		}
	}
	r.Status.update(func(c *CellStatus) {
		c.Started = time.Now()
		if r.Cell != nil {
			c.Cell = r.Cell.Name()
		}
	})
	in := &source{w: feed.NewWatcher(r.store, r.In, r.Feeds, r.from), news: time.Now()}
	tracks := &source{w: feed.NewWatcher(r.store, r.Tracks, []string{feed.Tracks}, r.from), news: time.Now()}
	finished, logged := true, time.Now()
	for ctx.Err() == nil {
		more := in.poll(ctx)
		more = tracks.poll(ctx) || more
		// The tracker is quick, but it comes after the sensors. Wait for it, unless
		// it has said nothing for long.
		until := in.ready
		if tracks.ready.Before(until) && time.Since(tracks.news) < patience {
			until = tracks.ready
		}
		n, err := r.take(ctx, in, tracks, until)
		if err != nil {
			return err
		}
		r.status(in, tracks)
		if n > 0 {
			finished, r.now.Idle = false, false
		}
		idle := len(in.waiting) == 0 && len(tracks.waiting) == 0 && time.Since(in.news) > quiet && time.Since(tracks.news) > quiet
		if idle && !finished {
			finished, r.now.Idle = true, true
			r.engine.Round()
			if err := r.flushFlags(); err != nil {
				return err
			}
			r.savedAt = time.Time{}
			r.log("no new files")
		}
		if r.now.Files > 0 && time.Since(r.savedAt) > 5*time.Second {
			if err := r.save(ctx); err != nil {
				return err
			}
		}
		if time.Since(logged) > 30*time.Second && !finished {
			logged = time.Now()
			r.log("fusing")
		}
		if more || n > 0 {
			continue
		}
		select {
		case <-ctx.Done():
		case <-time.After(pollEvery):
		}
	}
	c, cancel := context.WithTimeout(context.WithoutCancel(ctx), 60*time.Second)
	defer cancel()
	if r.now.Files > 0 && r.err == nil && r.CheckpointEvery > 0 && len(r.taken) > 0 && r.rounds > r.checkpointed {
		// So that the next owner, or the next start, goes on from here.
		if err := r.checkpoint(c, r.taken[len(r.taken)-1].at); err != nil {
			slog.Warn("writing a checkpoint at the end", "err", err)
		}
	}
	if r.now.Files > 0 {
		if err := r.save(c); err != nil {
			slog.Warn("saving the progress", "err", err)
		}
	}
	return ctx.Err()
}

func (r *runner) log(msg string) {
	slog.Info(msg, "simulated", r.now.Until.Format(time.RFC3339), "files", r.now.Files, "track points", r.now.Points,
		"entities", r.now.Entities, "records", r.now.Records, "flagged", r.now.Flagged)
}

// prior is what was trusted when the run began. It is kept with the results, so
// that a restart comes to the same: what is kept for later runs has moved on by
// then.
func (r *runner) prior(ctx context.Context, resumed bool) ([]byte, error) {
	key := r.home() + "/trust-before.json"
	if resumed {
		b, err := r.store.Get(ctx, key)
		if err != nil {
			return nil, fmt.Errorf("what was trusted when this run began: %w", err)
		}
		return b, nil
	}
	b := []byte("{}")
	if r.TrustState != "" && !r.TrustFresh {
		kept, err := r.store.Get(ctx, r.TrustState)
		switch {
		case err == nil:
			b = kept
		case !objstore.IsMissing(err):
			return nil, err
		}
	}
	return b, r.store.Put(ctx, key, b)
}

// tunedBefore is what settings were learned when the run began, kept with the
// results like the trust of before.
func (r *runner) tunedBefore(ctx context.Context, resumed bool) ([]byte, error) {
	key := r.Out + "/settings-before.json"
	if resumed {
		b, err := r.store.Get(ctx, key)
		if err == nil {
			return b, nil
		}
		if !objstore.IsMissing(err) {
			return nil, fmt.Errorf("the settings learned when this run began: %w", err)
		}
	}
	b := []byte("{}")
	if r.SettingsState != "" && !r.SettingsFresh {
		kept, err := r.store.Get(ctx, r.SettingsState)
		switch {
		case err == nil:
			b = kept
		case !objstore.IsMissing(err):
			return nil, err
		}
	}
	return b, r.store.Put(ctx, key, b)
}

func readTuned(b []byte) (*fusion.SettingsState, error) {
	s := new(fusion.SettingsState)
	if err := json.Unmarshal(b, s); err != nil {
		return nil, fmt.Errorf("the settings learned before: %w", err)
	}
	if s.Version == 0 {
		return nil, nil // nothing was learned
	}
	return s, nil
}

// keepTuned stores what was learned of settings, for the next run, once it
// has changed.
func (r *runner) keepTuned(ctx context.Context) error {
	t := r.engine.Tuner()
	if t == nil || r.SettingsState == "" || t.State.At <= r.tunedAt {
		return nil
	}
	b, err := json.Marshal(t.State)
	if err != nil {
		return err
	}
	if err := r.store.Put(ctx, r.SettingsState, b); err != nil {
		slog.Warn("keeping the learned settings", "err", err)
		return nil
	}
	r.tunedAt = t.State.At
	return nil
}

// readState reads what was trusted; "{}" is nothing.
func readState(b []byte) (*fusion.TrustState, error) {
	s := new(fusion.TrustState)
	if err := json.Unmarshal(b, s); err != nil {
		return nil, fmt.Errorf("the trust of before: %w", err)
	}
	return s, nil
}

// empty makes sure that there are no results of which nothing says whose they are.
func (r *runner) empty(ctx context.Context) error {
	if r.Cell != nil {
		return nil // the others write there too
	}
	for _, f := range []string{feed.Tracks, Entities, Flags, Consistency} {
		days, err := r.store.Folders(ctx, r.Out+"/"+f+"/")
		if err != nil {
			return err
		}
		if len(days) > 0 {
			return fmt.Errorf("%s has results but no fusion.json: %w", r.Out, ErrOther)
		}
	}
	return nil
}

func (r *runner) save(ctx context.Context) error {
	if err := errors.Join(r.pub.Flush(), r.memory.Wait()); err != nil {
		return err
	}
	if r.Held != nil && !r.Held() {
		return ErrLost
	}
	if err := r.keepTuned(ctx); err != nil {
		return err
	}
	if s := r.engine.Study(); s != nil && s.Seen != r.seen && (time.Since(r.taught) > teachEvery || r.ctx.Err() != nil || r.now.Idle) {
		if b, err := s.Encode(); err != nil {
			slog.Warn("keeping what the library was taught", "err", err)
		} else if err := r.store.Put(ctx, r.Out+"/"+Looks, b); err != nil {
			slog.Warn("keeping what the library was taught", "err", err)
		} else {
			r.taught, r.seen = time.Now(), s.Seen
		}
	}
	if r.learned && r.TrustState != "" {
		b, err := json.Marshal(r.engine.Checks().State())
		if err != nil {
			return err
		}
		if err := r.store.Put(ctx, r.TrustState, b); err != nil {
			slog.Warn("keeping the trust", "err", err)
		} else {
			r.learned = false
		}
	}
	if r.saved != nil {
		b, err := r.store.Get(ctx, r.key())
		switch {
		case objstore.IsMissing(err):
			return errOver
		case err != nil:
			slog.Warn("reading the progress", "err", err)
			return nil
		case string(b) != string(r.saved):
			return fmt.Errorf("another fusion writes to %s too", r.Out)
		}
	}
	b, err := json.MarshalIndent(r.now, "", " ")
	if err != nil {
		return err
	}
	if err := r.store.Put(ctx, r.key(), b); err != nil {
		slog.Warn("saving the progress", "err", err)
		return nil
	}
	r.saved, r.savedAt = b, time.Now()
	return nil
}

// take fuses the files of both sources up to a time, in the order in which they
// became available.
func (r *runner) take(ctx context.Context, in, tracks *source, until time.Time) (int, error) {
	var files []feed.File
	for _, s := range []*source{in, tracks} {
		var left []feed.File
		for _, f := range s.waiting {
			switch {
			case f.Available.After(until):
				left = append(left, f)
			case r.taking(f):
				files = append(files, f)
			}
		}
		s.waiting = left
	}
	if len(files) == 0 {
		return 0, nil
	}
	slices.SortFunc(files, func(a, b feed.File) int {
		if c := a.Available.Compare(b.Available); c != 0 {
			return c
		}
		if (a.Feed == feed.Tracks) != (b.Feed == feed.Tracks) {
			if a.Feed == feed.Tracks {
				return 1 // what the tracker made of a detection comes after it
			}
			return -1
		}
		return strings.Compare(a.ID, b.ID)
	})
	if r.now.First == "" {
		r.now.First = files[0].Key
		if r.was.First != "" && r.was.First != r.now.First {
			return 0, fmt.Errorf("%s has results of a run that began with another file: %w", r.Out, ErrOther)
		}
		// Say whose results these are before there are any.
		if err := r.save(ctx); err != nil {
			return 0, err
		}
	}
	for part := range slices.Chunk(files, chunk) {
		values, err := r.fetch(ctx, part)
		if err != nil {
			return 0, err
		}
		for i, v := range values {
			f := part[i]
			if v != nil && r.Cell != nil && !reads(r.Cell, v) {
				v = nil // another cell's
			}
			if v != nil {
				r.engine.Advance(float64(f.Available.UnixMilli()) / 1000)
				switch v := v.(type) {
				case *feed.TrackPoint:
					r.now.Points++
				case *feed.Detection:
					if err := r.flag(v); err != nil {
						return 0, err
					}
				}
				r.engine.Add(v)
				if r.err != nil {
					return 0, r.err
				}
			}
			r.now.Files++
			if onFile != nil {
				onFile(r.now.Files)
			}
			if t := f.Available.Truncate(time.Minute); t.After(r.now.Until) {
				r.now.Until = t
			}
			if err := r.track(ctx, f); err != nil {
				return 0, err
			}
		}
		if time.Since(r.savedAt) > 5*time.Second {
			if err := r.save(ctx); err != nil {
				return 0, err
			}
		}
	}
	return len(files), nil
}

// fetch reads files, each kind in its own way.
func (r *runner) fetch(ctx context.Context, files []feed.File) ([]any, error) {
	out := make([]any, len(files))
	var ms []feed.File
	var at []int
	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(32)
	for i, f := range files {
		if f.Feed != feed.Tracks {
			ms, at = append(ms, f), append(at, i)
			continue
		}
		g.Go(func() error {
			b, err := r.store.Get(gctx, f.Key)
			if err != nil && !objstore.IsMissing(err) {
				return err
			}
			p := new(feed.TrackPoint)
			if err == nil {
				err = json.Unmarshal(b, p)
			}
			if err != nil {
				slog.Warn("skipping a track file", "key", f.Key, "err", err)
				return nil
			}
			out[i] = p
			return nil
		})
	}
	vs, err := feedtracker.Fetch(ctx, r.store, ms)
	if err := errors.Join(err, g.Wait()); err != nil {
		return nil, err
	}
	for i, v := range vs {
		out[at[i]] = v
	}
	return out, nil
}

// put writes one result, unless it was stored before a restart.
func (r *runner) put(folder, id string, at time.Time, v any) error {
	if at.Before(r.was.Until) {
		return nil
	}
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return r.pub.Put(r.ctx, feed.Header{ID: id, Feed: folder, Available: at}, "json", func() ([]byte, error) { return b, nil })
}

// FlagFile holds the verdicts on all detections of one minute.
type FlagFile struct {
	Minute   time.Time        `json:"minute"`
	Verdicts []fusion.Verdict `json:"verdicts"`
}

func (r *runner) flag(d *feed.Detection) error {
	if r.Cell != nil && !r.Cell.Owns(d.Position.Lon, d.Position.Lat) {
		return nil
	}
	if m := d.Available.UTC().Truncate(time.Minute); !m.Equal(r.minute) {
		if err := r.flushFlags(); err != nil {
			return err
		}
		r.minute = m
	}
	v := r.Model.Judge(d)
	if len(v.Flags) > 0 {
		r.now.Flagged++
	}
	r.flags = append(r.flags, v)
	return nil
}

func (r *runner) flushFlags() error {
	if len(r.flags) == 0 {
		return nil
	}
	f := FlagFile{r.minute, r.flags}
	r.flags = nil
	name := "flags"
	if r.Cell != nil {
		name += "-" + r.Cell.Name()
	}
	return r.put(Flags, name, r.minute.Add(time.Minute-time.Millisecond), f)
}

// tell writes what a round has changed.
func (r *runner) tell() {
	g := r.engine.Graph
	if r.err != nil {
		return
	}
	if err := r.memory.Wait(); err != nil { // so that no older version comes last
		r.err = err
		return
	}
	at := time.UnixMilli(int64(g.Now * 1000)).UTC()
	for _, v := range r.engine.Revised() { // with the flags of the minute
		if r.Cell == nil || r.Cell.Owns(v.Lon, v.Lat) {
			r.flags = append(r.flags, v)
		}
	}
	news := r.engine.IDs.News()
	if r.cells != nil {
		news = r.cells.mine(r.Cell, news)
	}
	type out struct {
		record *fusion.Record
		point  *feed.TrackPoint
	}
	o := make([]out, len(news))
	trails := make([]*fusion.Piece, len(news))
	var eg errgroup.Group
	eg.SetLimit(runtime.GOMAXPROCS(0))
	for i := range news {
		if e := news[i].Entity; e != nil {
			eg.Go(func() error {
				trails[i] = e.Trail()
				return nil
			})
		}
	}
	eg.Wait()
	for i := range news {
		v := &news[i]
		if v.Entity == nil {
			o[i].record = v.Bare(at)
			continue
		}
		o[i].record = g.Record(v.Entity, trails[i], v, r.Settings)
		if trails[i] != nil && len(v.Entity.Nodes) > 0 && v.Status == feed.EntityOpen {
			p := g.Point(v.Entity, trails[i], v.ID, "confirmed")
			o[i].point = &p
		}
	}
	fail := func(err error) {
		if err != nil && r.err == nil {
			r.err = err
		}
	}
	for _, n := range o {
		r.now.Records++
		id := fmt.Sprintf("%s-v%04d", n.record.Entity, n.record.Version)
		fail(r.put(Entities, id, at, n.record))
		r.remember(at, n.record)
		if n.point != nil {
			fail(r.put(feed.Tracks, id, at, n.point))
		}
	}
	r.now.Entities = len(g.Entities)
	if r.Config.Trust {
		for _, f := range r.engine.Findings() {
			if r.Cell != nil {
				f.ID = r.Cell.Name() + "-" + f.ID
			}
			fail(r.put(Consistency, fmt.Sprintf("%s-v%02d", f.ID, f.Version), at, f))
		}
		r.trust(at, g.Now)
	}
}

// trust stores how far each feed and source is trusted after a round.
func (r *runner) trust(at time.Time, now float64) {
	if at.Before(r.was.Until) {
		return
	}
	r.learned = true
	b, err := json.Marshal(r.engine.Checks().TrustFile(now))
	if err != nil {
		r.err = err
		return
	}
	r.memory.Go(func() error { return r.store.Put(r.ctx, r.home()+"/trust.json", b) })
}

// remember stores the newest version where it is found by the entity's name.
func (r *runner) remember(at time.Time, rec *fusion.Record) {
	if at.Before(r.was.Until) {
		return
	}
	b, err := json.Marshal(rec)
	if err != nil {
		r.err = err
		return
	}
	key := r.Out + "/" + Memory + "/" + rec.Entity + ".json"
	r.memory.Go(func() error { return r.store.Put(r.ctx, key, b) })
}
