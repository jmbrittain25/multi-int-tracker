package mht

import (
	"container/heap"
	"slices"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
)

// never is the cost of a pairing that is not allowed.
const never = 1e9

// kbest gives the solutions of one assignment problem in order of cost, best
// first (Murty 1968, "An algorithm for ranking all the assignments in order of
// increasing cost"). Every row must be assigned; a pairing of cost never is not
// allowed.
type kbest struct {
	q      problems
	solved int // assignment problems solved
}

type problem struct {
	cost  [][]float64
	free  []int // rows that the partition may still vary, in order
	sol   []int // column of each row
	total float64
}

type problems []*problem

func (q problems) Len() int { return len(q) }
func (q problems) Less(i, j int) bool {
	if q[i].total != q[j].total {
		return q[i].total < q[j].total
	}
	return slices.Compare(q[i].sol, q[j].sol) < 0 // the same order on every run
}
func (q problems) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *problems) Push(x any)   { *q = append(*q, x.(*problem)) }
func (q *problems) Pop() any {
	o := *q
	p := o[len(o)-1]
	*q = o[:len(o)-1]
	return p
}

func newKbest(cost [][]float64) *kbest {
	k := &kbest{solved: 1}
	free := make([]int, len(cost))
	for i := range free {
		free[i] = i
	}
	if p := solve(cost, free); p != nil {
		k.q = problems{p}
	}
	return k
}

// solve finds the best solution of a problem, or nil if there is none.
func solve(cost [][]float64, free []int) *problem {
	if len(cost) == 0 {
		return &problem{cost: cost, free: free}
	}
	sol := feedtracker.Assign(cost)
	total := 0.0
	for r, c := range sol {
		if cost[r][c] >= never/2 {
			return nil
		}
		total += cost[r][c]
	}
	return &problem{cost: cost, free: free, sol: sol, total: total}
}

// peek is the cost of the next solution; ok is false when there is none.
func (k *kbest) peek() (total float64, ok bool) {
	if len(k.q) == 0 {
		return 0, false
	}
	return k.q[0].total, true
}

// next takes the next solution: the column of each row and the cost.
func (k *kbest) next() ([]int, float64) {
	p := heap.Pop(&k.q).(*problem)
	// Partition what is left: the k-th child keeps the pairings of the first
	// k-1 free rows and forbids that of the k-th.
	cost := p.cost
	for i, r := range p.free {
		c := clone(cost)
		c[r][p.sol[r]] = never
		k.solved++
		if q := solve(c, p.free[i:]); q != nil {
			heap.Push(&k.q, q)
		}
		// From here on, row r keeps its column.
		cost = clone(cost)
		for j := range cost[r] {
			if j != p.sol[r] {
				cost[r][j] = never
			}
		}
		for i2 := range cost {
			if i2 != r {
				cost[i2][p.sol[r]] = never
			}
		}
	}
	return p.sol, p.total
}

func clone(m [][]float64) [][]float64 {
	o := make([][]float64, len(m))
	for i := range m {
		o[i] = slices.Clone(m[i])
	}
	return o
}
