package fusion

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"slices"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Public IDs. The entities of the graph are the sampler's hypotheses, and their
// IDs (F...) are its own: a split always makes a new one, and so does a merge
// that is undone. The registry gives each entity an ID that the outside can hold
// on to: it is never renumbered and never given to another entity. After each
// round it maps the sampler's entities to public IDs by what they hold, compared
// with what was last published under each ID. Merges and splits become new
// versions with their lineage; an ID that was merged comes back if the merge is
// undone.

// Weights of what an entity holds, to compare it with what an ID held. A piece of
// a track counts with its detections.
const (
	streamWeight = 1000 // the self reports of one address are the surest sign of who it is
	imageWeight  = 2
	// backShare is how much of what is left of an ID that was merged an entity
	// must hold for the ID to come back.
	backShare = 0.5
)

// Registry maps the sampler's entities to public IDs. Its exported fields are all
// of its state: save it as JSON, and Load it beside a graph with the same
// entities. Signals and detections without a track go with the node or stream
// that they belong to, so they are not compared on their own.
type Registry struct {
	Prefix string `json:"prefix"` // of new IDs; shards that share the work need prefixes of their own
	Last   int    `json:"last"`   // number of the last ID given
	Rounds int    `json:"rounds"`
	// Hold is how many rounds in a row a split, a merge or its undoing must be
	// seen before it is published. 1 publishes at once.
	Hold int                  `json:"hold"`
	IDs  map[string]*Identity `json:"ids"`
	// Homes says, for each member, the ID that it was last published under. One
	// that was merged into another keeps its own members here, so that it can
	// come back with them.
	Homes map[string]string `json:"homes"`
	// Of is the public ID of each entity of the graph, by its internal ID.
	Of map[string]string `json:"of"`
	// Aliases are pieces that lost all their detections, each with the piece that
	// took most of them.
	Aliases map[string]string `json:"aliases,omitempty"`
	// Waiting are the changes that Hold keeps back, with the rounds in a row
	// that they were seen.
	Waiting map[string]int `json:"waiting,omitempty"`
	// HoldNew is the same for an entity made of nothing that was published
	// before: until then its detections are under no ID.
	HoldNew int `json:"hold_new"`

	// Log, if Keep is set, has every change of identity, to measure.
	Keep bool    `json:"-"`
	Log  []Event `json:"-"`
	// Horizon, if set, is how long an entity may go unseen before it is
	// dormant; else the graph's time to forget. It is asked when an entity
	// changed, so it may take its time.
	Horizon func(*Entity) float64 `json:"-"`
	// Took is the time that Update took, in all, and Frozen how many IDs had to
	// wait, summed over rounds.
	Took   time.Duration `json:"-"`
	Frozen int           `json:"-"`

	// Found again from the above after loading.
	ready bool
	of    map[*Entity]string
	byID  map[string]*Entity
	held  map[string]map[string]bool // by ID, the members whose home it is
	nodes map[string]*Node
	// streams that were in entities: one whose address turned out to be
	// another's still points to the entity that has that one now
	streams map[string]*Stream
	news    []Version
	// horizons are those of entities as they were
	horizons map[*Entity]horizonOf
}

// Identity is what the registry knows of one public ID.
type Identity struct {
	Version int     `json:"version"`
	Status  string  `json:"status"` // as in feed.EntityRecord
	Into    string  `json:"into,omitempty"`
	Sum     uint64  `json:"sum"`   // of all that its last version showed
	Build   uint64  `json:"build"` // of what it held
	First   float64 `json:"first"` // when it was given
}

// Version is one new version of a public ID that a round made.
type Version struct {
	ID         string
	Version    int
	Status     string
	Into       string
	SplitFrom  string
	MergedFrom []string
	SplitOff   []string
	// Entity is what the ID stands for now, or nil if it was merged or nothing is
	// left of it.
	Entity *Entity
}

// Event is one change of identity.
type Event struct {
	T     float64
	Kind  string // new, split, merge, back (a merge undone), dormant, awake
	ID    string
	Other string // where it came from or went to
}

func NewRegistry(prefix string) *Registry {
	return &Registry{Prefix: prefix, Hold: 2, HoldNew: 1, IDs: map[string]*Identity{}, Homes: map[string]string{}, Of: map[string]string{}, Aliases: map[string]string{}}
}

// News are the versions that the last update made, in order of ID.
func (r *Registry) News() []Version { return r.news }

// IDOf is the public ID of an entity: the one it is published under, which a
// change that Hold keeps back has not touched yet. Empty if it has none yet.
func (r *Registry) IDOf(e *Entity) string {
	if r == nil || r.of == nil {
		return ""
	}
	return r.of[e]
}

// Current is the newest version of the ID of an entity, as it stands.
func (r *Registry) Current(e *Entity) *Version {
	id := r.IDOf(e)
	x := r.IDs[id]
	if x == nil {
		return &Version{ID: e.ID, Status: feed.EntityOpen, Entity: e}
	}
	return &Version{ID: id, Version: x.Version, Status: x.Status, Into: x.Into, Entity: e}
}

// record is the start of the record of a version.
func (v *Version) record(at time.Time) *Record {
	return &Record{Entity: v.ID, Version: v.Version, Issued: at, Status: v.Status, Into: v.Into, SplitFrom: v.SplitFrom,
		MergedFrom: v.MergedFrom, SplitOff: v.SplitOff, Parts: []Part{}, Path: []PathItem{}, Classes: []feed.Guess{}}
}

// Bare is the record of a version without an entity: one that was merged, or of
// which nothing is left.
func (v *Version) Bare(at time.Time) *Record { return v.record(at) }

// members calls f with each member of an entity and its weight.
func members(e *Entity, f func(key string, w float64, n *Node)) {
	for _, n := range e.Nodes {
		w := float64(imageWeight)
		if n.Piece != nil {
			w = float64(max(1, len(n.Piece.Hits)))
		}
		f(n.ID, w, n)
	}
	if e.Stream != nil {
		f("@"+e.Stream.ID, streamWeight, nil)
	}
}

// root is the ID that an ID was merged into, through all merges.
func (r *Registry) root(id string) string {
	for range 64 {
		x := r.IDs[id]
		if x == nil || x.Status != feed.EntityMerged || x.Into == "" {
			return id
		}
		id = x.Into
	}
	return id
}

func (r *Registry) setHome(key, id string) {
	if was := r.Homes[key]; was != "" {
		delete(r.held[was], key)
	}
	r.Homes[key] = id
	if r.held[id] == nil {
		r.held[id] = map[string]bool{}
	}
	r.held[id][key] = true
}

// newID gives the next ID that no one has.
func (r *Registry) newID() string {
	for {
		r.Last++
		id := fmt.Sprintf("%s%07d", r.Prefix, r.Last)
		if r.IDs[id] == nil {
			return id
		}
	}
}

// prepare finds again what is not saved.
func (r *Registry) prepare(g *Graph) {
	r.ready = true
	r.of, r.byID, r.held, r.nodes = map[*Entity]string{}, map[string]*Entity{}, map[string]map[string]bool{}, map[string]*Node{}
	r.horizons, r.streams = map[*Entity]horizonOf{}, map[string]*Stream{}
	for k, id := range r.Homes {
		if r.held[id] == nil {
			r.held[id] = map[string]bool{}
		}
		r.held[id][k] = true
	}
	for _, e := range g.sorted() {
		for _, n := range e.Nodes {
			r.nodes[n.ID] = n
		}
		if id := r.Of[e.ID]; id != "" && r.IDs[id] != nil {
			r.of[e], r.byID[id] = id, e
		}
	}
}

// node is the node of a member that is still in the graph, through aliases.
func (r *Registry) node(g *Graph, key string) *Node {
	for range 8 {
		if n := r.nodes[key]; n != nil && n.ent != nil && g.Entities[n.ent] {
			return n
		}
		if key = r.Aliases[key]; key == "" {
			return nil
		}
	}
	return nil
}

// where is the entity that a member is in now, and its weight there; nil if it
// is gone.
func (r *Registry) where(g *Graph, key string) (*Entity, float64) {
	if key[0] == '@' {
		s := g.Streams[key[1:]]
		if s == nil {
			s = r.streams[key[1:]]
		}
		if s != nil && s.ent != nil && g.Entities[s.ent] {
			return s.ent, streamWeight
		}
		return nil, 0
	}
	n := r.node(g, key)
	switch {
	case n == nil:
		return nil, 0
	case n.Piece != nil:
		return n.ent, float64(max(1, len(n.Piece.Hits)))
	}
	return n.ent, imageWeight
}

// horizon is how long an entity may go unseen before it is dormant.
func (r *Registry) horizon(g *Graph, e *Entity, sum uint64) float64 {
	if r.Horizon == nil {
		if g.Forget > 0 {
			return g.Forget
		}
		return math.Inf(1)
	}
	if h, ok := r.horizons[e]; ok && h.sum == sum {
		return h.v
	}
	v := r.Horizon(e)
	r.horizons[e] = horizonOf{sum, v}
	return v
}

type horizonOf struct {
	sum uint64
	v   float64
}

// sweep forgets members that are gone from the graph: they count for nothing.
// Addresses stay, because an entity that reports itself can come back.
func (r *Registry) sweep(g *Graph) {
	for k, id := range r.Homes {
		if k[0] != '@' && r.node(g, k) == nil {
			delete(r.Homes, k)
			delete(r.held[id], k)
		}
	}
	for k, n := range r.nodes {
		if n.ent == nil || !g.Entities[n.ent] {
			delete(r.nodes, k)
		}
	}
	for k := range r.Aliases {
		if r.Homes[k] == "" {
			delete(r.Aliases, k)
		}
	}
	for e := range r.horizons {
		if !g.Entities[e] {
			delete(r.horizons, e)
		}
	}
}

// Gone says that a piece lost all its detections, most of them to another one.
func (r *Registry) Gone(piece, to string) {
	if to != "" && to != piece {
		r.Aliases[piece] = to
	}
	delete(r.nodes, piece)
}

// Update maps the entities of the graph to public IDs after a round, and gives
// the versions to publish.
func (r *Registry) Update(g *Graph) []Version {
	began := time.Now()
	defer func() { r.Took += time.Since(began) }()
	if !r.ready {
		r.prepare(g)
	}
	now := g.Now
	r.news = nil
	ents := g.sorted()
	if r.Rounds++; r.Rounds%12 == 0 {
		r.sweep(g)
	}

	// What changed in what entities hold.
	sums := map[*Entity]uint64{}
	var cands []*Entity
	isCand := map[*Entity]bool{}
	affected := map[string]bool{}
	for _, e := range ents {
		sum, build := e.fingerprint()
		if g.warn != nil && e.Stream != nil {
			for _, w := range g.warn(e.Stream.ID) { // a new doubt is news of its own
				for i := range len(w) {
					sum = (sum ^ uint64(w[i])) * 1099511628211
				}
			}
		}
		sums[e] = sum
		for _, n := range e.Nodes {
			r.nodes[n.ID] = n
		}
		if e.Stream != nil {
			r.streams[e.Stream.ID] = e.Stream
		}
		id := r.of[e]
		if id != "" && r.byID[id] == e && r.IDs[id].Build == build {
			continue
		}
		cands, isCand[e] = append(cands, e), true
		if id != "" {
			affected[id] = true
		}
		members(e, func(k string, _ float64, _ *Node) {
			if h := r.Homes[k]; h != "" {
				affected[h] = true
			}
		})
	}
	for e, id := range r.of {
		if !g.Entities[e] {
			affected[id] = true
			delete(r.of, e)
			if r.byID[id] == e {
				delete(r.byID, id)
			}
		}
	}
	for _, id := range slices.Sorted(maps.Keys(affected)) {
		if x := r.byID[id]; x != nil && !isCand[x] {
			cands, isCand[x] = append(cands, x), true
			members(x, func(k string, _ float64, _ *Node) {
				if h := r.Homes[k]; h != "" {
					affected[h] = true
				}
			})
		}
	}
	slices.SortFunc(cands, func(a, b *Entity) int { return cmp.Compare(a.ID, b.ID) })
	index := map[*Entity]int{}
	for i, x := range cands {
		index[x] = i
	}

	// What each holds of each ID.
	own := make([]map[string]float64, len(cands))
	for i, x := range cands {
		own[i] = map[string]float64{}
		members(x, func(k string, w float64, _ *Node) { own[i][r.Homes[k]] += w })
	}
	got := make([]string, len(cands))
	taken := map[string]bool{}
	type pair struct {
		i  int
		id string
		w  float64
	}
	assign := func(pairs []pair) {
		slices.SortFunc(pairs, func(a, b pair) int {
			return cmp.Or(cmp.Compare(b.w, a.w), cmp.Compare(r.IDs[a.id].First, r.IDs[b.id].First), cmp.Compare(a.id, b.id), cmp.Compare(a.i, b.i))
		})
		for _, p := range pairs {
			if got[p.i] == "" && !taken[p.id] {
				got[p.i], taken[p.id] = p.id, true
			}
		}
	}
	// An ID that is not merged goes to the entity that holds most of its own.
	var pairs []pair
	for i := range cands {
		for id, w := range own[i] {
			if x := r.IDs[id]; x != nil && x.Status != feed.EntityMerged {
				pairs = append(pairs, pair{i, id, w})
			}
		}
	}
	assign(pairs)
	// One that was merged comes back if an entity on its own holds the most of
	// what is left of it.
	pairs = pairs[:0]
	live := map[string]float64{}
	for i := range cands {
		if got[i] != "" {
			continue
		}
		for id, w := range own[i] {
			if x := r.IDs[id]; x == nil || x.Status != feed.EntityMerged || taken[id] {
				continue
			}
			if _, ok := live[id]; !ok {
				for k := range r.held[id] {
					_, w := r.where(g, k)
					live[id] += w
				}
			}
			if w >= backShare*live[id] {
				pairs = append(pairs, pair{i, id, w})
			}
		}
	}
	assign(pairs)

	// The changes that this makes.
	type change struct {
		kind, id, other string
		i               int // the entity, for new IDs
	}
	var changes []change
	idNow := func(x *Entity) string {
		if i, ok := index[x]; ok {
			return got[i]
		}
		return r.of[x]
	}
	main := func(i int) string { // the ID that held most of what an entity holds
		best, w := "", 0.0
		for _, id := range slices.Sorted(maps.Keys(own[i])) {
			if id != "" && own[i][id] > w {
				best, w = id, own[i][id]
			}
		}
		if best == "" {
			return ""
		}
		return r.root(best)
	}
	for i := range cands {
		switch id := got[i]; {
		case id == "": // it gets a new ID, called #i until it has it
			if from := main(i); from != "" {
				changes = append(changes, change{"split", fmt.Sprint("#", i), from, i})
			} else {
				changes = append(changes, change{"new", fmt.Sprint("#", i), "", i})
			}
		case r.IDs[id].Status == feed.EntityMerged:
			from := r.root(r.IDs[id].Into)
			changes = append(changes, change{"back", id, from, i})
		}
	}
	// IDs that no entity took went into another, or there is nothing left of them.
	for _, id := range slices.Sorted(maps.Keys(affected)) {
		x := r.IDs[id]
		if taken[id] || x == nil || x.Status == feed.EntityMerged {
			continue
		}
		into := map[string]float64{}
		for k := range r.held[id] {
			if e, w := r.where(g, k); e != nil {
				to := idNow(e)
				if i, ok := index[e]; ok && to == "" {
					to = fmt.Sprint("#", i)
				}
				if to != "" && to != id {
					into[to] += w
				}
			}
		}
		best, w := "", 0.0
		for _, to := range slices.Sorted(maps.Keys(into)) {
			if into[to] > w {
				best, w = to, into[to]
			}
		}
		if best != "" {
			changes = append(changes, change{"merge", id, best, -1})
		} else if x.Status != feed.EntityDormant {
			changes = append(changes, change{"end", id, "", -1})
		}
	}

	// Hold keeps back what has not been seen in rounds before. A change that
	// touches an ID that waits, waits too.
	key := func(c change) (string, int) {
		first := ""
		if c.i >= 0 {
			members(cands[c.i], func(k string, _ float64, _ *Node) {
				if first == "" || k < first {
					first = k
				}
			})
		}
		switch c.kind {
		case "new":
			return "new " + first, r.HoldNew
		case "split":
			return "split " + c.other + " " + first, r.Hold
		case "back", "merge":
			return c.kind + " " + c.id + " " + c.other, r.Hold
		}
		return "", 1
	}
	waited := r.Waiting
	r.Waiting = map[string]int{}
	frozen := map[string]bool{}
	wait := func(c change, k string) {
		if k != "" {
			r.Waiting[k] = waited[k] + 1
		}
		for _, id := range []string{c.id, c.other} {
			if id != "" {
				frozen[id] = true
			}
		}
	}
	var kept []change
	for _, c := range changes {
		if k, hold := key(c); waited[k]+1 < hold {
			wait(c, k)
			continue
		}
		kept = append(kept, c)
	}
	for again := len(frozen) > 0; again; {
		again = false
		var still []change
		for _, c := range kept {
			if frozen[c.id] || frozen[c.other] {
				again = again || c.id != "" && !frozen[c.id] || c.other != "" && !frozen[c.other]
				k, _ := key(c)
				wait(c, k)
				continue
			}
			still = append(still, c)
		}
		kept = still
	}
	for id := range frozen {
		if id[0] != '#' {
			r.Frozen++
		}
	}

	// Make the changes.
	lineage := map[string]*Version{}
	line := func(id string) *Version {
		v := lineage[id]
		if v == nil {
			v = &Version{ID: id}
			lineage[id] = v
		}
		return v
	}
	note := func(kind, id, other string) {
		if r.Keep {
			r.Log = append(r.Log, Event{now, kind, id, other})
		}
	}
	named := map[string]string{} // #i to the new ID
	for _, c := range kept {
		if c.kind == "new" || c.kind == "split" {
			named[c.id] = r.newID()
		}
	}
	for _, c := range kept {
		if to, ok := named[c.other]; ok {
			c.other = to
		}
		switch c.kind {
		case "new", "split":
			id := named[c.id]
			r.IDs[id] = &Identity{Status: feed.EntityOpen, First: now}
			got[c.i] = id
			note(c.kind, id, c.other)
			if c.kind == "split" {
				line(id).SplitFrom = c.other
				line(c.other).SplitOff = append(line(c.other).SplitOff, id)
			}
		case "back":
			note("back", c.id, c.other)
			r.IDs[c.id].Status, r.IDs[c.id].Into = feed.EntityOpen, ""
			line(c.id).SplitFrom = c.other
			line(c.other).SplitOff = append(line(c.other).SplitOff, c.id)
		case "merge":
			note("merge", c.id, c.other)
			r.IDs[c.id].Status, r.IDs[c.id].Into = feed.EntityMerged, c.other
			if x := r.byID[c.id]; x != nil && r.of[x] == c.id {
				delete(r.of, x) // mapped again below
			}
			delete(r.byID, c.id)
			line(c.id).Into = c.other
			line(c.other).MergedFrom = append(line(c.other).MergedFrom, c.id)
		case "end":
			note("dormant", c.id, "")
			r.IDs[c.id].Status = feed.EntityDormant
			line(c.id).Status = feed.EntityDormant
		}
	}

	// Take the new mapping, but for what waits.
	for i, e := range cands {
		id := got[i]
		if id == "" || frozen[id] {
			// Until the change holds, it stays what it was published as.
			if was := main(i); was != "" {
				r.of[e] = was
			} else {
				delete(r.of, e)
			}
			continue
		}
		if old := r.of[e]; old != id && r.byID[old] == e {
			delete(r.byID, old)
		}
		r.of[e], r.byID[id] = id, e
		r.Of[e.ID] = id
		_, build := e.fingerprint()
		members(e, func(k string, _ float64, n *Node) {
			// What an ID that went into this one held stays its own.
			if h := r.Homes[k]; h != id && (h == "" || r.IDs[h] == nil || r.IDs[h].Status != feed.EntityMerged || r.root(h) != id) {
				r.setHome(k, id)
			}
			if n != nil {
				r.nodes[k] = n
			}
		})
		r.IDs[id].Build = build
	}

	// Publish: what changed in content, status or lineage.
	out := map[string]*Version{}
	publish := func(id string, v *Version) {
		x := r.IDs[id]
		x.Version++
		v.ID, v.Version = id, x.Version
		x.Status, x.Into = v.Status, v.Into
		if l := lineage[id]; l != nil {
			v.SplitFrom, v.MergedFrom, v.SplitOff = l.SplitFrom, l.MergedFrom, l.SplitOff
		}
		out[id] = v
	}
	for id, e := range r.byID {
		if frozen[id] || !g.Entities[e] || r.of[e] != id {
			continue
		}
		x := r.IDs[id]
		status := feed.EntityOpen
		if _, to := e.Span(); now-to > r.horizon(g, e, sums[e]) {
			status = feed.EntityDormant
		}
		if x.Sum == sums[e] && x.Status == status && lineage[id] == nil {
			continue
		}
		if x.Status == feed.EntityDormant && status == feed.EntityOpen && x.Version > 0 && lineage[id] == nil {
			note("awake", id, "")
		} else if status == feed.EntityDormant && x.Status != feed.EntityDormant {
			note("dormant", id, "")
		}
		x.Sum = sums[e]
		publish(id, &Version{Status: status, Entity: e})
	}
	for _, id := range slices.Sorted(maps.Keys(lineage)) {
		l := lineage[id]
		if out[id] != nil || frozen[id] {
			continue
		}
		switch {
		case l.Into != "":
			publish(id, &Version{Status: feed.EntityMerged, Into: l.Into})
		case l.Status == feed.EntityDormant:
			publish(id, &Version{Status: feed.EntityDormant})
		}
	}
	for _, id := range slices.Sorted(maps.Keys(out)) {
		v := out[id]
		slices.Sort(v.MergedFrom)
		slices.Sort(v.SplitOff)
		r.news = append(r.news, *v)
	}
	for k, id := range r.Of {
		if x := r.byID[id]; x == nil || x.ID != k || !g.Entities[x] {
			delete(r.Of, k)
		}
	}
	return r.news
}

// Adopt takes in an entity that another shard published, so that the entity
// keeps its ID when it crosses into this one. Versions older than the one known
// change nothing.
func (r *Registry) Adopt(rec *feed.EntityRecord) {
	x := r.IDs[rec.Entity]
	if x == nil {
		x = &Identity{First: float64(rec.FirstSeen.UnixMilli()) / 1000}
		r.IDs[rec.Entity] = x
	}
	if rec.Version <= x.Version {
		return
	}
	x.Version, x.Status, x.Into, x.Sum, x.Build = rec.Version, rec.Status, rec.Into, 0, 0
	if rec.Status != feed.EntityMerged { // else its members are with the one it went into
		for _, p := range rec.Parts {
			r.Homes[fmt.Sprintf("%s.%d", p.Track, p.Part)] = rec.Entity
		}
		for _, id := range rec.Images {
			r.Homes[id] = rec.Entity
		}
		if rec.Address != "" {
			r.Homes["@"+rec.Address] = rec.Entity
		}
	}
	r.ready = false // to find again who holds what
}

// Load makes a registry ready for use after it was read from JSON.
func (r *Registry) Load() {
	r.ready = false
	for _, m := range []*map[string]string{&r.Homes, &r.Of, &r.Aliases} {
		if *m == nil {
			*m = map[string]string{}
		}
	}
	if r.IDs == nil {
		r.IDs = map[string]*Identity{}
	}
	r.Hold, r.HoldNew = max(r.Hold, 1), max(r.HoldNew, 1)
}
