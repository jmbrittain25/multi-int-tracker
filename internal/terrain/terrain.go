// Package terrain knows where there is water in the region of the simulated
// feeds, the eastern Mediterranean. A tracker for other places needs another map.
package terrain

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/json"
	"io"
	"math"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
)

// The map comes from multi-int-sim, whose cmd/hifi-prep makes it and names its sources.
const (
	west, south = 21.5, 29.5
	per         = 1200 // cells a degree: about 90 m
	width       = 16 * per
	height      = 12 * per
)

//go:embed data/water.bin.gz
var waterFile []byte

//go:embed data/coasts.json.gz
var coastsFile []byte

func unzip(b []byte) []byte {
	z, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		panic(err)
	}
	o, err := io.ReadAll(z)
	if err != nil {
		panic(err)
	}
	return o
}

// water has one bit a cell, row 0 in the south.
var water = sync.OnceValue(func() []byte {
	b := unzip(waterFile)
	const w = width / 8
	for k := w; k < len(b); k++ { // rows are stored as what changes from the one before
		b[k] ^= b[k-w]
	}
	return b
})

// coast is a finer map of a port or an airfield by the sea: one bit for each
// 5 m, 1000 by 1000 around its centre.
type coast struct {
	Lon, Lat, Radius float64
	Water            []byte

	kx, ky float64 // metres a degree
	also   *coast  // another one whose cells overlap with it
}

func (c *coast) wet(e, n float64) bool {
	x, y := int(e/5+500), int(n/5+500)
	if e < -2500 || n < -2500 || x >= 1000 || y >= 1000 {
		return false
	}
	k := y*1000 + x
	return c.Water[k>>3]>>(k&7)&1 == 1
}

const (
	nearPer = 20 // cells a degree of the table that says which coast is near
	nearW   = 16 * nearPer
	nearH   = 12 * nearPer
)

// near has the coast that covers each cell, if any.
var near = sync.OnceValue(func() []*coast {
	var all []*coast
	if err := json.Unmarshal(unzip(coastsFile), &all); err != nil {
		panic(err)
	}
	o := make([]*coast, nearW*nearH)
	for _, c := range all {
		c.kx, c.ky = geo.Offset(c.Lon, c.Lat, c.Lon+1, c.Lat+1)
		dx, dy := c.Radius/c.kx, c.Radius/c.ky
		for y := int((c.Lat - dy - south) * nearPer); y <= int((c.Lat+dy-south)*nearPer); y++ {
			for x := int((c.Lon - dx - west) * nearPer); x <= int((c.Lon+dx-west)*nearPer); x++ {
				if k := y*nearW + x; o[k] == nil {
					o[k] = c
				} else {
					o[k].also = c // Piraeus has two harbours
				}
			}
		}
	}
	return o
})

// IsWater reports whether a place is sea or a large lake: to 5 m at ports and
// coastal airfields, and to 90 m elsewhere. Outside the region nothing is.
func IsWater(lon, lat float64) bool {
	if x, y := (lon-west)*nearPer, (lat-south)*nearPer; x >= 0 && y >= 0 && x < nearW && y < nearH {
		for s := near()[int(y)*nearW+int(x)]; s != nil; s = s.also {
			e, n := (lon-s.Lon)*s.kx, (lat-s.Lat)*s.ky
			if math.Hypot(e, n) < s.Radius {
				return s.wet(e, n)
			}
		}
	}
	x, y := (lon-west)*per, (lat-south)*per
	if !(x >= 0 && y >= 0 && x < width && y < height) {
		return false
	}
	c, r := int(x), int(y)
	return water()[r*(width/8)+c>>3]>>(c&7)&1 == 1
}
