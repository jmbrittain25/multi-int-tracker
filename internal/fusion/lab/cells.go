package lab

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/region"
)

// Cells splits a recording by region, as replicas of the fusion that share the
// work do: each cell's engine gets what was measured in its cell and in a band
// around it, and the tracker's points there.
type Cells struct {
	Grid  region.Grid
	Items [][]int // by cell, indices of the items it gets
	Pts   [][]int // by cell, indices of the track points
	// Owner of each item, by where it was measured.
	Owner []int
}

// where is the place of an item, and the box of a signal that has only a region.
func where(it *Item) (lon, lat float64, box *[4]float64) {
	switch {
	case it.Detection != nil:
		return it.Detection.Position.Lon, it.Detection.Position.Lat, nil
	case it.Classified != nil:
		return it.Classified.Position.Lon, it.Classified.Position.Lat, nil
	case it.Report != nil:
		return it.Report.Position.Lon, it.Report.Position.Lat, nil
	}
	s := it.Signal
	if s.Position != nil {
		return s.Position.Lon, s.Position.Lat, nil
	}
	b := [4]float64{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}
	for _, p := range s.Region {
		b[0], b[1], b[2], b[3] = min(b[0], p[0]), min(b[1], p[1]), max(b[2], p[0]), max(b[3], p[1])
	}
	return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, &b
}

// Area is the box that holds every measurement with a place.
func (r *Recording) Area() Box {
	b := Box{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}
	for i := range r.Items {
		if r.Items[i].Signal != nil {
			continue
		}
		lon, lat, _ := where(&r.Items[i])
		b[0], b[1], b[2], b[3] = min(b[0], lon), min(b[1], lat), max(b[2], lon), max(b[3], lat)
	}
	return b
}

// Split gives each cell its share.
func (r *Recording) Split(g region.Grid, pts []feedtracker.Point) *Cells {
	c := &Cells{Grid: g, Items: make([][]int, g.Len()), Pts: make([][]int, g.Len()), Owner: make([]int, len(r.Items))}
	for i := range r.Items {
		lon, lat, box := where(&r.Items[i])
		c.Owner[i] = g.Cell(lon, lat)
		var near []int
		if box != nil {
			near = g.Touching(*box)
		} else {
			near = g.Near(lon, lat)
		}
		for _, k := range near {
			c.Items[k] = append(c.Items[k], i)
		}
	}
	for i := range pts {
		for _, k := range g.Near(pts[i].Lon, pts[i].Lat) {
			c.Pts[k] = append(c.Pts[k], i)
		}
	}
	return c
}

// CellResult is what the engine of one cell made.
type CellResult struct {
	Cell     int
	Items    int
	Points   int
	Seconds  float64           // of the processor, on one thread
	Entities map[string]string // by detection
}

// FuseCell runs the engine of one cell over its share.
func (r *Recording) FuseCell(ctx context.Context, c *Cells, k int, pts []feedtracker.Point, cfg fusion.Config, l *fusion.Learned, libs fusion.Libraries) CellResult {
	sub := &Recording{Start: r.Start, End: r.End, Beings: r.Beings}
	for _, i := range c.Items[k] {
		sub.Items = append(sub.Items, r.Items[i])
	}
	var mine []feedtracker.Point
	for _, i := range c.Pts[k] {
		mine = append(mine, pts[i])
	}
	e := fusion.NewEngine(cfg, l, libs)
	began := time.Now()
	sub.FuseFrom(ctx, e, mine, Position{}, nil)
	return CellResult{Cell: k, Items: len(sub.Items), Points: len(mine), Seconds: time.Since(began).Seconds(), Entities: Entities(e)}
}

// Join gives every detection the entity of the engine of the cell where it was
// measured, with one name across cells for entities that engines of
// neighbouring cells made of the same detections in the band between them: at
// least least of them. That stands in for the registry of IDs, which takes the
// IDs of a neighbour's records over. With least zero, nothing is joined: each
// cell names its own.
func (r *Recording) Join(c *Cells, res []CellResult, least int) map[string]string {
	name := func(k int, e string) string { return fmt.Sprintf("c%d.%s", k, e) }
	parent := map[string]string{}
	var find func(x string) string
	find = func(x string) string {
		p, ok := parent[x]
		if !ok || p == x {
			return x
		}
		root := find(p)
		parent[x] = root
		return root
	}
	if least > 0 {
		shared := map[[2]string]int{}
		for i := range r.Items {
			d := r.Items[i].Detection
			if d == nil {
				continue
			}
			var names []string
			for _, x := range res {
				if e := x.Entities[d.ID]; e != "" {
					names = append(names, name(x.Cell, e))
				}
			}
			slices.Sort(names)
			for a := range names {
				for b := a + 1; b < len(names); b++ {
					shared[[2]string{names[a], names[b]}]++
				}
			}
		}
		pairs := make([][2]string, 0, len(shared))
		for p, n := range shared {
			if n >= least {
				pairs = append(pairs, p)
			}
		}
		slices.SortFunc(pairs, func(a, b [2]string) int {
			if a[0] != b[0] {
				return cmpString(a[0], b[0])
			}
			return cmpString(a[1], b[1])
		})
		for _, p := range pairs {
			a, b := find(p[0]), find(p[1])
			if a != b {
				parent[max(a, b)] = min(a, b)
			}
		}
	}
	byCell := map[int]CellResult{}
	for _, x := range res {
		byCell[x.Cell] = x
	}
	o := map[string]string{}
	for i := range r.Items {
		d := r.Items[i].Detection
		if d == nil {
			continue
		}
		k := c.Owner[i]
		if e := byCell[k].Entities[d.ID]; e != "" {
			o[d.ID] = find(name(k, e))
		}
	}
	return o
}

func cmpString(a, b string) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// Crossers are the true entities whose detections lie in more than one cell.
func (r *Recording) Crossers(c *Cells) map[string]bool {
	cells := map[string]map[int]bool{}
	for i := range r.Items {
		it := &r.Items[i]
		if it.Detection == nil || len(it.Entities) == 0 {
			continue
		}
		e := it.Entities[0]
		if cells[e] == nil {
			cells[e] = map[int]bool{}
		}
		cells[e][c.Owner[i]] = true
	}
	o := map[string]bool{}
	for e, ks := range cells {
		if len(ks) > 1 {
			o[e] = true
		}
	}
	return o
}

// PairsOf are the pairs of Pairs whose true entity is in a set, or not.
func PairsOf(pairs [][2]string, set map[string]bool, in bool) [][2]string {
	var o [][2]string
	for _, p := range pairs {
		if set[p[0]] == in {
			o = append(o, p)
		}
	}
	return o
}
