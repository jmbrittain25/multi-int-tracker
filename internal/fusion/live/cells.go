package live

import (
	"errors"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Shards is the folder under the output prefix with the state of each cell,
// when replicas share the work by region: shards/<cell>/fusion.json, its
// checkpoints and its trust.
const Shards = "shards"

// Region is one cell of the area, as package shard makes them.
type Region interface {
	Name() string
	// Reads says whether the engine of the cell reads what is measured at a
	// place: in the cell or in the band around it.
	Reads(lon, lat float64) bool
	ReadsBox(box [4]float64) bool
	// Owns says whether a place lies in the cell itself. The cell writes the
	// entities whose newest node lies in it, and flags its own detections.
	Owns(lon, lat float64) bool
}

// ErrLost says that the lease of a cell was lost: another replica owns it now.
var ErrLost = errors.New("the lease of the cell is lost")

// reads says whether a cell takes a file.
func reads(c Region, v any) bool {
	switch v := v.(type) {
	case *feed.Detection:
		return c.Reads(v.Position.Lon, v.Position.Lat)
	case *feed.TrackPoint:
		return c.Reads(v.Lon, v.Lat)
	case *feed.Report:
		return c.Reads(v.Position.Lon, v.Position.Lat)
	case *feed.Classified:
		return c.Reads(v.Position.Lon, v.Position.Lat)
	case *feed.Signal:
		if v.Position != nil {
			return c.Reads(v.Position.Lon, v.Position.Lat)
		}
		b := [4]float64{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}
		for _, p := range v.Region {
			b[0], b[1], b[2], b[3] = min(b[0], p[0]), min(b[1], p[1]), max(b[2], p[0]), max(b[3], p[1])
		}
		return len(v.Region) > 0 && c.ReadsBox(b)
	}
	return true
}

// cellIDs stands in for the registry of IDs within one cell, until that of the
// fusion can take over records of neighbours: public IDs carry the name of the
// cell, so that cells never give one ID twice, and versions are counted for
// each public ID, over what this cell wrote.
type cellIDs struct {
	Name     string         `json:"name"`
	Versions map[string]int `json:"versions"` // by public ID, the last version written
}

func newCellIDs(name string) *cellIDs { return &cellIDs{Name: name, Versions: map[string]int{}} }

func (c *cellIDs) id(engine string) string {
	if engine == "" {
		return ""
	}
	return c.Name + "." + engine
}

// where is the newest place of an entity.
func where(e *fusion.Entity) (lon, lat float64, ok bool) {
	if n := len(e.Nodes); n > 0 {
		b := e.Nodes[n-1].B
		return b.Lon, b.Lat, true
	}
	if e.Stream != nil && len(e.Stream.Reports) > 0 {
		k := e.Stream.Reports[len(e.Stream.Reports)-1]
		return k.Lon, k.Lat, true
	}
	return 0, 0, false
}

// mine keeps the entities that the cell owns, and of those that ended the ones
// that it wrote before.
func (c *cellIDs) mine(r Region, changed []*fusion.Entity, gone []fusion.Gone) ([]*fusion.Entity, []fusion.Gone) {
	var o []*fusion.Entity
	for _, e := range changed {
		if lon, lat, ok := where(e); ok && r.Owns(lon, lat) {
			o = append(o, e)
		}
	}
	var g []fusion.Gone
	for _, x := range gone {
		if c.Versions[c.id(x.ID)] > 0 {
			g = append(g, x)
		}
	}
	return o, g
}

// public gives a record, and its track point if any, the public ID and the
// next version.
func (c *cellIDs) public(rec *fusion.Record, p *feed.TrackPoint) {
	rec.Entity, rec.Into = c.id(rec.Entity), c.id(rec.Into)
	c.Versions[rec.Entity]++
	rec.Version = c.Versions[rec.Entity]
	if p != nil {
		p.ID = rec.Entity
	}
}
