package fusion

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// ids is a graph whose entities a test puts together by hand.
type ids struct {
	t *testing.T
	g *Graph
	r *Registry
	n map[string]*Node
}

func newIDs(t *testing.T) *ids {
	g := NewGraph(Trained(), Uses{})
	r := NewRegistry("E")
	r.Hold = 1
	return &ids{t, g, r, map[string]*Node{}}
}

// node is a piece of a track with so many detections, seen from t on.
func (x *ids) node(id string, hits int, t float64) *Node {
	n := &Node{ID: id, Piece: &Piece{ID: id, Hits: make([]*Hit, hits)}, Size: hits, A: Kin{T: t}, B: Kin{T: t + 60}}
	x.n[id] = n
	return n
}

// set makes the entities of the graph anew: each is a list of node IDs.
func (x *ids) set(groups ...string) {
	clear(x.g.Entities)
	for _, grp := range groups {
		var ns []*Node
		for _, id := range strings.Fields(grp) {
			ns = append(ns, x.n[id])
		}
		x.g.alone(ns, nil)
	}
}

// round updates the registry and says what it published, as "ID vN status".
func (x *ids) round() []string {
	x.g.Now += 300
	var o []string
	for _, v := range x.r.Update(x.g) {
		s := fmt.Sprintf("%s v%d %s", v.ID, v.Version, v.Status)
		if v.Into != "" {
			s += " into " + v.Into
		}
		if v.SplitFrom != "" {
			s += " from " + v.SplitFrom
		}
		if len(v.MergedFrom) > 0 {
			s += " merged " + strings.Join(v.MergedFrom, ",")
		}
		if len(v.SplitOff) > 0 {
			s += " off " + strings.Join(v.SplitOff, ",")
		}
		o = append(o, s)
	}
	return o
}

// of is the public ID of the entity that holds a node.
func (x *ids) of(node string) string { return x.r.IDOf(x.n[node].ent) }

func (x *ids) want(got []string, want ...string) {
	x.t.Helper()
	if !slices.Equal(got, want) {
		x.t.Errorf("published\n %v\nwant\n %v", got, want)
	}
}

func TestIDsMergeAndUndo(t *testing.T) {
	x := newIDs(t)
	x.node("a.0", 50, 0)
	x.node("b.0", 20, 0)
	x.set("a.0", "b.0")
	x.want(x.round(), "E0000001 v1 open", "E0000002 v1 open")
	x.want(x.round()) // nothing changed
	x.node("a.1", 30, 100)
	x.set("a.0 a.1 b.0")
	x.want(x.round(), "E0000001 v2 open merged E0000002", "E0000002 v2 merged into E0000001")
	if x.of("b.0") != "E0000001" {
		t.Error("b.0 is in", x.of("b.0"))
	}
	// The merge is undone: the old ID comes back, never a new one.
	x.set("a.0 a.1", "b.0")
	x.want(x.round(), "E0000001 v3 open off E0000002", "E0000002 v3 open from E0000001")
	if x.of("b.0") != "E0000002" || x.of("a.1") != "E0000001" {
		t.Error("after the undone merge:", x.of("a.0"), x.of("b.0"))
	}
	// The same merge again, the other way round by size: the ID that held more
	// keeps its ID.
	x.node("b.1", 200, 200)
	x.set("a.0 a.1", "b.0 b.1")
	x.want(x.round(), "E0000002 v4 open")
	x.set("a.0 a.1 b.0 b.1")
	x.want(x.round(), "E0000001 v4 merged into E0000002", "E0000002 v5 open merged E0000001")
	if x.r.Last != 2 {
		t.Error("IDs given:", x.r.Last)
	}
}

func TestIDsSplit(t *testing.T) {
	x := newIDs(t)
	x.node("a.0", 50, 0)
	x.node("a.1", 10, 100)
	x.node("a.2", 70, 200)
	x.set("a.0 a.1 a.2")
	x.want(x.round(), "E0000001 v1 open")
	// The smaller part gets a new ID, whichever internal entity it is.
	x.set("a.0", "a.1 a.2")
	x.want(x.round(), "E0000001 v2 open off E0000002", "E0000002 v1 open from E0000001")
	if x.of("a.2") != "E0000001" || x.of("a.0") != "E0000002" {
		t.Error("a.0, a.2 are", x.of("a.0"), x.of("a.2"))
	}
	// Joined again, the new ID is merged into the old one, and stays so.
	x.set("a.0 a.1 a.2")
	x.want(x.round(), "E0000001 v3 open merged E0000002", "E0000002 v2 merged into E0000001")
	x.want(x.round())
}

func TestIDsStreamWeighs(t *testing.T) {
	x := newIDs(t)
	x.node("a.0", 300, 0)
	x.node("b.0", 10, 0)
	x.set("a.0")
	s := &Stream{ID: "AIS:1"}
	x.g.Streams[s.ID] = s
	e := x.g.alone([]*Node{x.n["b.0"]}, s)
	_ = e
	x.want(x.round(), "E0000001 v1 open", "E0000002 v1 open")
	// The track that reports itself keeps its ID, though the other has more detections.
	e.take([]*Node{x.n["a.0"], x.n["b.0"]}, s)
	for k := range x.g.Entities {
		if k != e {
			delete(x.g.Entities, k)
		}
	}
	x.want(x.round(), "E0000001 v2 merged into E0000002", "E0000002 v2 open merged E0000001")
}

func TestIDsHold(t *testing.T) {
	x := newIDs(t)
	x.r.Hold = 2
	x.node("a.0", 50, 0)
	x.node("b.0", 20, 0)
	x.set("a.0", "b.0")
	x.want(x.round(), "E0000001 v1 open", "E0000002 v1 open")
	// A merge that lasts one round is never published.
	x.set("a.0 b.0")
	x.want(x.round())
	if x.of("b.0") != "E0000001" {
		t.Error("while it waits, b.0 is", x.of("b.0"))
	}
	x.set("a.0", "b.0")
	x.want(x.round())
	if x.of("b.0") != "E0000002" {
		t.Error("b.0 is", x.of("b.0"))
	}
	// One that holds two rounds is.
	x.set("a.0 b.0")
	x.want(x.round())
	x.want(x.round(), "E0000001 v2 open merged E0000002", "E0000002 v2 merged into E0000001")
	// Undoing it waits as well.
	x.node("c.0", 5, 300)
	x.set("a.0", "b.0 c.0")
	x.want(x.round())
	x.want(x.round(), "E0000001 v3 open off E0000002", "E0000002 v3 open from E0000001")
}

// A registry saved and loaded goes on as one that never stopped.
func TestIDsSaveAndLoad(t *testing.T) {
	steps := [][]string{{"a.0", "b.0"}, {"a.0 b.0"}, {"a.0", "b.0", "c.0"}, {"a.0 c.0", "b.0"}, {"a.0", "b.0 c.0"}}
	run := func(stop int) []string {
		x := newIDs(t)
		x.node("a.0", 50, 0)
		x.node("b.0", 20, 0)
		x.node("c.0", 30, 0)
		var o []string
		for i, s := range steps {
			if i == stop {
				b, err := json.Marshal(x.r)
				if err != nil {
					t.Fatal(err)
				}
				r := new(Registry)
				if err := json.Unmarshal(b, r); err != nil {
					t.Fatal(err)
				}
				r.Load()
				x.r = r
			}
			x.set(s...)
			o = append(o, x.round()...)
			o = append(o, "--")
		}
		return o
	}
	all := run(-1)
	for stop := range steps {
		if got := run(stop); !slices.Equal(got, all) {
			t.Errorf("loaded before step %d:\n %v\nnot\n %v", stop, got, all)
		}
	}
}

func TestIDsDormantAndAdopt(t *testing.T) {
	x := newIDs(t)
	x.node("a.0", 50, 0)
	x.set("a.0")
	x.g.Now = 0
	x.r.Horizon = func(*Entity) float64 { return 3600 }
	if v := x.r.Update(x.g); len(v) != 1 || v[0].Status != feed.EntityOpen {
		t.Fatal(v)
	}
	x.g.Now = 7200
	if v := x.r.Update(x.g); len(v) != 1 || v[0].Status != feed.EntityDormant || v[0].Entity == nil {
		t.Error("not dormant:", v)
	}
	// Nothing is left of it: it stays dormant, without a new version.
	clear(x.g.Entities)
	if v := x.r.Update(x.g); len(v) != 0 {
		t.Error(v)
	}

	// Another shard published an entity with these parts: here it keeps its ID.
	y := newIDs(t)
	y.r.Prefix = "F"
	y.node("t9.0", 40, 0)
	y.node("t9.1", 40, 100)
	y.set("t9.0")
	y.want(y.round(), "F0000001 v1 open")
	y.r.Adopt(&feed.EntityRecord{Entity: "E0000077", Version: 4, Status: feed.EntityOpen, FirstSeen: time.Unix(0, 0),
		Parts: []feed.EntityPart{{Track: "t9", Part: 1}}})
	y.set("t9.0 t9.1")
	y.want(y.round(), "E0000077 v5 open merged F0000001", "F0000001 v2 merged into E0000077")
}

func TestIDsHoldNew(t *testing.T) {
	x := newIDs(t)
	x.r.HoldNew = 2
	x.node("a.0", 50, 0)
	x.set("a.0")
	x.want(x.round())
	x.want(x.round(), "E0000001 v1 open")
	// A new piece that is joined in the next round never has an ID of its own.
	x.node("a.1", 5, 100)
	x.set("a.0", "a.1")
	x.want(x.round())
	if x.of("a.1") != "" {
		t.Error("a.1 is", x.of("a.1"))
	}
	x.set("a.0 a.1")
	x.want(x.round(), "E0000001 v2 open")
	if x.r.Last != 1 {
		t.Error("IDs given:", x.r.Last)
	}
}

// Random regroupings: every ID is held by one entity at most, and an ID ends
// only when nothing of it is left.
func TestIDsRandom(t *testing.T) {
	for _, hold := range [][2]int{{1, 1}, {2, 1}, {1, 2}, {3, 2}} {
		x := newIDs(t)
		x.r.Hold, x.r.HoldNew, x.r.Keep = hold[0], hold[1], true
		x.r.Horizon = func(*Entity) float64 { return math.Inf(1) } // all is seen in the end
		rnd := rand.New(rand.NewPCG(uint64(hold[0]), uint64(hold[1])))
		var all []string
		for i := range 12 {
			id := fmt.Sprintf("n%d.0", i)
			x.node(id, 1+rnd.IntN(50), float64(i))
			all = append(all, id)
		}
		groups := []string{strings.Join(all, " ")}
		for round := range 300 {
			if rnd.IntN(3) > 0 { // a change now and then; else the same again
				k := 1 + rnd.IntN(5)
				g := make([][]string, k)
				for _, id := range all {
					j := rnd.IntN(k)
					g[j] = append(g[j], id)
				}
				groups = groups[:0]
				for _, ids := range g {
					if len(ids) > 0 {
						groups = append(groups, strings.Join(ids, " "))
					}
				}
			}
			before := map[string]string{}
			for _, id := range all {
				before[id] = x.r.Homes[id]
			}
			x.set(groups...)
			for _, v := range x.round() {
				if strings.Contains(v, " dormant") {
					t.Logf("homes before: %v", before)
					t.Logf("groups: %q", groups)
					t.Fatalf("hold %v round %d: %s ends, but all is still there", hold, round, v)
				}
			}
			seen := map[string]bool{}
			for e := range x.g.Entities {
				id := x.r.IDOf(e)
				if id != "" && seen[id] && x.r.Hold == 1 && x.r.HoldNew == 1 {
					t.Fatalf("hold %v round %d: %s is held twice", hold, round, id)
				}
				seen[id] = true
			}
			for id, e := range x.r.byID {
				if x.r.IDs[id].Status == feed.EntityMerged {
					t.Fatalf("hold %v round %d: %s is merged but stands for %s", hold, round, id, e.ID)
				}
			}
		}
		f := map[string]int{}
		for _, ev := range x.r.Log {
			f[ev.Kind]++
		}
		t.Logf("hold %v: %d IDs, %v", hold, x.r.Last, f)
	}
}
