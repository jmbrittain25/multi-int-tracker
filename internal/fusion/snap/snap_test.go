package snap

import (
	"bytes"
	"math/rand/v2"
	"strings"
	"testing"
	"time"
)

type node struct {
	Name  string
	next  *node
	peers []*node
	w     [3]float64
	k     kin
	by    map[*node]int
	words map[string][]float64
	empty []int
	none  []int
	at    time.Time
	any   any
	f     func()
	big   *table
}

type kin struct {
	T, X float64
	n    int32
	ok   bool
}

type table struct{ rows [1000]float64 }

type root struct {
	nodes  []*node
	byName map[string]*node
	rnd    *rand.Rand
	seq    int
	iface  shaper
	shared *node
	set    map[*node]bool
	cells  map[[2]int][]kin
}

type shaper interface{ area() float64 }

type square struct{ side float64 }

func (s square) area() float64 { return s.side * s.side }

func build(tab *table) *root {
	r := &root{byName: map[string]*node{}, rnd: rand.New(rand.NewPCG(1, 2)), seq: 7, iface: square{3},
		set: map[*node]bool{}, cells: map[[2]int][]kin{{1, 2}: {{1, 2, 3, true}}}}
	for i := range 50 {
		n := &node{Name: strings.Repeat("x", i%5), w: [3]float64{float64(i), -1, 2}, k: kin{float64(i), 1, int32(i), i%2 == 0},
			by: map[*node]int{}, words: map[string][]float64{"a": {1, 2}, "b": nil}, empty: []int{}, at: time.Unix(int64(i), 5).UTC(), big: tab}
		if i%3 == 0 {
			n.f = func() {}
		}
		if i%4 == 0 {
			n.any = &kin{T: 1}
		}
		r.nodes = append(r.nodes, n)
		r.byName[n.Name+string(rune('a'+i))] = n
	}
	for i, n := range r.nodes {
		n.next = r.nodes[(i+1)%len(r.nodes)] // a cycle
		for j := range i % 4 {
			p := r.nodes[(i*7+j)%len(r.nodes)]
			n.peers = append(n.peers, p)
			n.by[p] = j
		}
		if i%5 == 0 {
			r.set[n] = true
		}
	}
	r.shared = r.nodes[3]
	r.rnd.Uint64()
	return r
}

func TestRoundTrip(t *testing.T) {
	tab := &table{}
	reg := NewRegistry(&rand.PCG{}, square{}, &kin{})
	o := Options{External: []any{tab}, Registry: reg}
	a := build(tab)
	var buf bytes.Buffer
	st, err := Write(&buf, a, o)
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Funcs) != 17 {
		t.Errorf("%d functions found, want 17: %v", len(st.Funcs), st.Funcs)
	}
	b := new(root)
	if _, err := Read(bytes.NewReader(buf.Bytes()), b, o); err != nil {
		t.Fatal(err)
	}
	for _, n := range a.nodes {
		n.f = nil // not written
	}
	if d := Diff(a, b, o); d != "" {
		t.Fatal(d)
	}
	if b.shared != b.nodes[3] || b.nodes[49].next != b.nodes[0] || b.nodes[0].big != tab {
		t.Error("objects are not shared as they were")
	}
	if b.nodes[0].none != nil || b.nodes[0].empty == nil {
		t.Error("nil and empty slices are not told apart")
	}
	if a.rnd.Uint64() != b.rnd.Uint64() {
		t.Error("the random source goes on otherwise")
	}
	// Written again, the same bytes, but for maps keyed by pointers.
	b.nodes[1].k.X = 2
	if d := Diff(a, b, o); !strings.Contains(d, ".k.X") {
		t.Errorf("a changed field is not found: %q", d)
	}
}

func TestRefuses(t *testing.T) {
	a := build(&table{})
	var buf bytes.Buffer
	_, err := Write(&buf, a, Options{Registry: NewRegistry(&rand.PCG{})})
	if err == nil || !strings.Contains(err.Error(), "root.iface") {
		t.Errorf("an unregistered type in an interface: %v", err)
	}
	reg := NewRegistry(&rand.PCG{}, square{}, &kin{})
	buf.Reset()
	if _, err := Write(&buf, a, Options{Registry: reg}); err != nil {
		t.Fatal(err)
	}
	type other struct{ root }
	if _, err := Read(bytes.NewReader(buf.Bytes()), new(other), Options{Registry: reg}); err != ErrSchema {
		t.Errorf("another type: %v", err)
	}
}
