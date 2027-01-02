// Package shard shares the work of the fusion among replicas by region. The
// area is cut into a grid of cells; each cell is owned by one replica at a
// time, through a lease in S3, and its engine reads what was measured in the
// cell and in a band around it, so that joins across a border still work.
// Cells move between replicas at a file boundary, through their checkpoint.
package shard

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/live"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/region"
	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// Options of a replica.
type Options struct {
	// Live are the options of the fusion, the same for every cell.
	Live live.Options
	Grid region.Grid
	// Replica names this one among the others, such as the name of its pod.
	Replica string
	// Beat is how often it says that it lives, renews its leases and looks
	// whether cells must move. TTL is how long a heartbeat and a lease last
	// without being renewed.
	Beat, TTL time.Duration
}

// Heartbeat is what a replica says of itself, every Beat, under
// shards/replicas/.
type Heartbeat struct {
	Replica string            `json:"replica"`
	At      time.Time         `json:"at"`
	Expires time.Time         `json:"expires"`
	Cells   []live.CellStatus `json:"cells"`
}

// Replica is one copy of the fusion among others. Run it until ctx ends.
type Replica struct {
	Options
	store  *objstore.Store
	b      *bucket
	mu     sync.Mutex
	cells  map[string]*running
	beats  []Heartbeat // of all, at the last look
	alive  time.Time   // of the last beat
	ready  bool
	failed map[string]time.Time // cells whose engine ended with an error, and when
}

type running struct {
	cell   cell
	lease  *held
	status *live.Status
	cancel context.CancelFunc
	done   chan struct{}
	err    error
	lost   bool
	ending bool       // it is handed on
	mu     sync.Mutex // over lease
}

// New makes a replica.
func New(s *objstore.Store, o Options) (*Replica, error) {
	b, err := newBucket(s.Config)
	if err != nil {
		return nil, err
	}
	if o.Beat == 0 {
		o.Beat = 5 * time.Second
	}
	if o.TTL == 0 {
		o.TTL = 30 * time.Second
	}
	return &Replica{Options: o, store: s, b: b, cells: map[string]*running{}, failed: map[string]time.Time{}}, nil
}

func (r *Replica) home() string { return r.Live.Out + "/" + live.Shards }

func (r *Replica) leaseKey(cell string) string { return r.home() + "/leases/" + cell + ".json" }

func (r *Replica) beatKey(name string) string { return r.home() + "/replicas/" + name + ".json" }

// region is one cell, as package live needs it.
type cell struct {
	g region.Grid
	k int
}

func (c cell) Name() string                 { return c.g.Name(c.k) }
func (c cell) Reads(lon, lat float64) bool  { return c.g.Reads(c.k, lon, lat) }
func (c cell) ReadsBox(box [4]float64) bool { return slices.Contains(c.g.Touching(box), c.k) }
func (c cell) Owns(lon, lat float64) bool   { return c.g.Cell(lon, lat) == c.k }
func (r *Replica) names() (o []string) {
	for k := range r.Grid.Len() {
		o = append(o, r.Grid.Name(k))
	}
	return
}

// Run works until ctx ends, then hands its cells on: each writes a checkpoint
// and gives up its lease, so that the others go on from there.
func (r *Replica) Run(ctx context.Context) error {
	slog.Info("replica", "name", r.Replica, "cells", r.Grid.Len(), "area", r.Grid.Box, "band", r.Grid.Band)
	go live.Watch(ctx, r.store, 15*time.Second, map[string][]string{r.Live.In: {feed.MTI}, r.Live.Tracks: {feed.Tracks}}, func(t time.Time) {
		r.mu.Lock()
		defer r.mu.Unlock()
		for _, c := range r.cells {
			c.status.Seen(t)
		}
	})
	tick := time.NewTicker(r.Beat)
	defer tick.Stop()
	for ctx.Err() == nil {
		if err := r.beat(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("heartbeat", "err", err)
		}
		select {
		case <-ctx.Done():
		case <-tick.C:
		}
	}
	// Hand everything on.
	c, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Minute)
	defer cancel()
	r.mu.Lock()
	all := make([]*running, 0, len(r.cells))
	for _, x := range r.cells {
		all = append(all, x)
	}
	r.mu.Unlock()
	var wg sync.WaitGroup
	for _, x := range all {
		wg.Go(func() { r.stop(c, x) })
	}
	wg.Wait()
	r.b.remove(c, r.beatKey(r.Replica))
	return ctx.Err()
}

// beat says that this replica lives, renews its leases, and takes or hands on
// cells as the replicas that live now share them.
func (r *Replica) beat(ctx context.Context) error {
	now := time.Now()
	r.mu.Lock()
	hb := Heartbeat{Replica: r.Replica, At: now, Expires: now.Add(r.TTL)}
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for k := range r.cells {
			if !yield(k) {
				return
			}
		}
	}) {
		hb.Cells = append(hb.Cells, r.cells[name].status.Get())
	}
	r.mu.Unlock()
	b, _ := json.Marshal(hb)
	if err := r.store.Put(ctx, r.beatKey(r.Replica), b); err != nil {
		return err
	}
	beats, err := r.heartbeats(ctx)
	if err != nil {
		return err
	}
	var alive []string
	for _, x := range beats {
		if x.Expires.After(now) {
			alive = append(alive, x.Replica)
		}
	}
	if !slices.Contains(alive, r.Replica) {
		alive = append(alive, r.Replica)
	}
	want := region.Assign(r.names(), alive)
	r.mu.Lock()
	r.beats, r.alive, r.ready = beats, now, true
	r.mu.Unlock()
	for k := range r.Grid.Len() {
		name := r.Grid.Name(k)
		r.mu.Lock()
		x := r.cells[name]
		r.mu.Unlock()
		switch {
		case x != nil && x.finished():
			if x.err != nil && !errors.Is(x.err, context.Canceled) && !errors.Is(x.err, live.ErrLost) {
				r.failed[name] = now
			}
			r.drop(ctx, x)
		case x != nil:
			// Renewed also while it is handed on, which takes as long as its
			// checkpoint.
			x.mu.Lock()
			err := r.b.renew(ctx, r.leaseKey(name), x.lease, r.TTL)
			if errors.Is(err, errChanged) {
				slog.Warn("the lease is lost", "cell", name)
				x.lost = true
				x.cancel()
			} else if err != nil {
				slog.Warn("renewing a lease", "cell", name, "err", err)
			}
			hand := want[name] != r.Replica && !x.ending && !x.lost
			x.ending = x.ending || hand
			x.mu.Unlock()
			if hand {
				// Another should own it now: hand it on through its checkpoint.
				go r.stop(context.WithoutCancel(ctx), x)
			}
		case want[name] == r.Replica && now.Sub(r.failed[name]) > time.Minute:
			r.start(ctx, cell{r.Grid, k})
		}
	}
	return nil
}

// heartbeats reads those of all replicas.
func (r *Replica) heartbeats(ctx context.Context) ([]Heartbeat, error) {
	list, err := r.store.List(ctx, r.home()+"/replicas/")
	if err != nil {
		return nil, err
	}
	var o []Heartbeat
	for _, f := range list {
		b, err := r.store.Get(ctx, f.Key)
		if err != nil {
			continue // it may have just gone
		}
		var h Heartbeat
		if json.Unmarshal(b, &h) == nil {
			o = append(o, h)
		}
	}
	return o, nil
}

// start takes the lease of a cell and runs its engine, from its checkpoint.
func (r *Replica) start(ctx context.Context, c cell) {
	name := c.Name()
	h, err := r.b.acquire(ctx, r.leaseKey(name), name, r.Replica, r.TTL)
	if err != nil {
		slog.Warn("taking a lease", "cell", name, "err", err)
		return
	}
	if h == nil {
		return // another holds it still, as it hands it on
	}
	cctx, cancel := context.WithCancel(ctx)
	x := &running{cell: c, lease: h, status: &live.Status{}, cancel: cancel, done: make(chan struct{})}
	o := r.Live
	o.Cell, o.Status = c, x.status
	if o.TrustState != "" { // learned in each cell on its own
		o.TrustState = strings.TrimSuffix(o.TrustState, ".json") + "-" + name + ".json"
	}
	o.Held = func() bool { return r.holds(cctx, x) }
	r.mu.Lock()
	r.cells[name] = x
	r.mu.Unlock()
	slog.Info("owning a cell", "cell", name, "token", h.Token)
	go func() {
		defer close(x.done)
		x.err = live.Run(cctx, r.store, o)
		if x.err != nil && !errors.Is(x.err, context.Canceled) {
			slog.Warn("the engine of a cell ended", "cell", name, "err", x.err)
		}
	}()
}

// holds says whether the lease of a cell is still held. Near its end it renews
// it at once, rather than wait for the next beat, so that a slow beat does not
// stop the cell.
func (r *Replica) holds(ctx context.Context, x *running) bool {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.lost {
		return false
	}
	if time.Until(x.lease.Expires) > r.TTL/2 {
		return true
	}
	err := r.b.renew(ctx, r.leaseKey(x.cell.Name()), x.lease, r.TTL)
	if errors.Is(err, errChanged) {
		x.lost = true
		return false
	}
	return time.Now().Before(x.lease.Expires)
}

func (x *running) finished() bool {
	select {
	case <-x.done:
		return true
	default:
		return false
	}
}

// stop ends the engine of a cell, which writes a checkpoint, and gives up its
// lease.
func (r *Replica) stop(ctx context.Context, x *running) {
	x.cancel()
	<-x.done
	r.drop(ctx, x)
}

func (r *Replica) drop(ctx context.Context, x *running) {
	name := x.cell.Name()
	r.mu.Lock()
	if r.cells[name] == x {
		delete(r.cells, name)
	}
	r.mu.Unlock()
	x.mu.Lock()
	if x.lost {
		x.mu.Unlock()
		return
	}
	err := r.b.release(ctx, r.leaseKey(name), x.lease)
	x.mu.Unlock()
	if err != nil {
		slog.Warn("giving up a lease", "cell", name, "err", err)
		return
	}
	slog.Info("handed a cell on", "cell", name)
}

// Report is what the endpoints of this replica show.
func (r *Replica) Report() live.Report {
	r.mu.Lock()
	defer r.mu.Unlock()
	rep := live.Report{Replica: r.Replica, Ready: r.ready, Alive: time.Since(r.alive) < 4*r.TTL || r.alive.IsZero()}
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for k := range r.cells {
			if !yield(k) {
				return
			}
		}
	}) {
		rep.Cells = append(rep.Cells, r.cells[name].status.Get())
	}
	// The whole, from the heartbeats: this replica's own cells as they are now.
	owned := map[string]live.CellStatus{}
	now := time.Now()
	for _, h := range r.beats {
		if h.Replica == r.Replica || !h.Expires.After(now) {
			continue
		}
		rep.Replicas++
		for _, c := range h.Cells {
			owned[c.Cell] = c
		}
	}
	rep.Replicas++
	for _, c := range rep.Cells {
		owned[c.Cell] = c
	}
	for _, name := range r.names() {
		c, ok := owned[name]
		if !ok {
			rep.Unowned++
			continue
		}
		rep.BehindSum += c.Behind
		rep.BehindMax = max(rep.BehindMax, c.Behind)
		rep.Waiting += c.Waiting
	}
	return rep
}

// ParseGrid reads cells such as 3x3 and an area such as 21,29,38,42.
func ParseGrid(cells, area string, band float64) (region.Grid, error) {
	g := region.Grid{Band: band}
	if _, err := fmt.Sscanf(strings.ToLower(cells), "%dx%d", &g.NX, &g.NY); err != nil || g.NX < 1 || g.NY < 1 {
		return g, fmt.Errorf("cells: %q is not like 3x3", cells)
	}
	if _, err := fmt.Sscanf(area, "%f,%f,%f,%f", &g.Box[0], &g.Box[1], &g.Box[2], &g.Box[3]); err != nil || g.Box[2] <= g.Box[0] || g.Box[3] <= g.Box[1] {
		return g, fmt.Errorf("area: %q is not west,south,east,north", area)
	}
	return g, nil
}
