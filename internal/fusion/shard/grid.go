// Package shard shares the work of the fusion among replicas by region. The
// area is cut into a grid of cells; each cell is owned by one replica at a
// time, through a lease in S3, and its engine reads what was measured in the
// cell and in a band around it, so that joins across a border still work.
// Cells move between replicas at a file boundary, through their checkpoint.
package shard

import (
	"fmt"
	"math"
)

// Grid is cells over an area, in degrees. Cells at the edge reach on without
// end, so that every place has a cell.
type Grid struct {
	Box    [4]float64 // west, south, east, north
	NX, NY int
	// Band is how far beyond its cell, in degrees, the engine of a cell reads.
	Band float64
}

// Len is the number of cells.
func (g Grid) Len() int { return max(1, g.NX) * max(1, g.NY) }

func (g Grid) index(v, lo, hi float64, n int) int {
	if n <= 1 {
		return 0
	}
	i := int(math.Floor((v - lo) / (hi - lo) * float64(n)))
	return min(max(i, 0), n-1)
}

// Cell is the cell of a place.
func (g Grid) Cell(lon, lat float64) int {
	return g.index(lat, g.Box[1], g.Box[3], g.NY)*max(1, g.NX) + g.index(lon, g.Box[0], g.Box[2], g.NX)
}

// Bounds of a cell: west, south, east and north; infinite at the edges.
func (g Grid) Bounds(k int) [4]float64 {
	nx, ny := max(1, g.NX), max(1, g.NY)
	x, y := k%nx, k/nx
	w, h := (g.Box[2]-g.Box[0])/float64(nx), (g.Box[3]-g.Box[1])/float64(ny)
	b := [4]float64{g.Box[0] + float64(x)*w, g.Box[1] + float64(y)*h, g.Box[0] + float64(x+1)*w, g.Box[1] + float64(y+1)*h}
	if x == 0 {
		b[0] = math.Inf(-1)
	}
	if y == 0 {
		b[1] = math.Inf(-1)
	}
	if x == nx-1 {
		b[2] = math.Inf(1)
	}
	if y == ny-1 {
		b[3] = math.Inf(1)
	}
	return b
}

// Touching are the cells whose area with its band meets a box.
func (g Grid) Touching(box [4]float64) []int {
	var o []int
	for k := range g.Len() {
		b := g.Bounds(k)
		if box[2] >= b[0]-g.Band && box[0] < b[2]+g.Band && box[3] >= b[1]-g.Band && box[1] < b[3]+g.Band {
			o = append(o, k)
		}
	}
	return o
}

// Near are the cells whose engines read what is measured at a place.
func (g Grid) Near(lon, lat float64) []int { return g.Touching([4]float64{lon, lat, lon, lat}) }

// Reads says whether the engine of cell k reads what is measured at a place.
func (g Grid) Reads(k int, lon, lat float64) bool {
	b := g.Bounds(k)
	return lon >= b[0]-g.Band && lon < b[2]+g.Band && lat >= b[1]-g.Band && lat < b[3]+g.Band
}

// Name of a cell, as in keys: c<column>-<row>.
func (g Grid) Name(k int) string { return fmt.Sprintf("c%d-%d", k%max(1, g.NX), k/max(1, g.NX)) }
