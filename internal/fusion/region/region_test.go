package region

import (
	"fmt"
	"slices"
	"testing"
)

func TestGrid(t *testing.T) {
	g := Grid{Box: [4]float64{20, 30, 38, 42}, NX: 3, NY: 2, Band: 0.5}
	if g.Len() != 6 || g.Cell(21, 31) != 0 || g.Cell(37, 41) != 5 || g.Cell(0, 0) != 0 || g.Cell(50, 50) != 5 {
		t.Fatal("places fall into the wrong cells")
	}
	// A place near the border between the first two cells is read by both,
	// owned by one.
	if near := g.Near(25.8, 31); !slices.Equal(near, []int{0, 1}) {
		t.Errorf("read by %v", near)
	}
	if g.Cell(25.8, 31) != 0 || !g.Reads(1, 25.8, 31) || g.Reads(2, 25.8, 31) {
		t.Error("owner or readers are wrong")
	}
}

// When a replica comes, only cells move to it; none move between the others.
func TestAssign(t *testing.T) {
	var cells []string
	for k := range 9 {
		cells = append(cells, fmt.Sprintf("c%d", k))
	}
	a := Assign(cells, []string{"r1", "r2"})
	b := Assign(cells, []string{"r1", "r2", "r3"})
	moved := 0
	for _, c := range cells {
		if a[c] != b[c] {
			moved++
			if b[c] != "r3" {
				t.Errorf("%s went from %s to %s", c, a[c], b[c])
			}
		}
	}
	if moved == 0 {
		t.Error("the new replica got nothing")
	}
}
