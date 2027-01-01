package lab

import (
	"testing"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// The cutter follows a tracker that changes its mind: in the end each
// detection is in a piece of the track that named it last, and nowhere else.
func TestMindChanges(t *testing.T) {
	r, err := Load("testdata/levant.gob.zst", 0)
	if err != nil {
		t.Fatal(err)
	}
	plain := r.Kinematic()
	pts, made := Mind{Swap: 2, Doubt: 4, Fragment: 2, Restart: 1, Seed: 3}.Unsure(plain)
	t.Logf("%+v", made)
	if made.Swaps == 0 || made.Doubts == 0 || made.Fragments == 0 || made.Starts == 0 {
		t.Fatal("the stand-in changed its mind too little")
	}
	// The doubts are taken back: the tracker's last word on each detection is
	// as before, but for swaps, fragments and restarts.
	if same := Sources(Mind{Doubt: 4, Seed: 3}.unsureOnly(plain)); len(same) == 0 {
		t.Fatal("nothing")
	} else {
		was := Sources(plain)
		moved := 0
		for d, tr := range same {
			if was[d] != tr {
				moved++
			}
		}
		if moved > len(was)/50 {
			t.Errorf("doubts left %d of %d detections elsewhere", moved, len(was))
		}
	}
	cut := fusion.NewCutter(fusion.DefaultCut, fusion.Trained().Gate)
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil {
			cut.Detect(d)
		}
	}
	in := map[string]*fusion.Piece{}
	seen := map[*fusion.Piece]bool{}
	var pieces []*fusion.Piece
	for i := range pts {
		for _, p := range cut.Track(&pts[i].TrackPoint) {
			if !seen[p] {
				seen[p] = true
				pieces = append(pieces, p)
			}
		}
	}
	for _, p := range pieces {
		for _, h := range p.Hits {
			if q := in[h.ID]; q != nil {
				t.Fatalf("%s is in %s and %s", h.ID, q.ID, p.ID)
			}
			in[h.ID] = p
		}
	}
	last := Sources(pts)
	wrong := 0
	for id, p := range in {
		if last[id] != p.Track {
			wrong++
		}
	}
	if wrong > 0 {
		t.Errorf("%d of %d detections are not with the track that named them last", wrong, len(in))
	}
	m := cut.Mind
	t.Logf("%+v", m)
	if m.Withdrawn == 0 || m.Emptied == 0 || m.Late > m.Withdrawn/20 {
		t.Errorf("the cutter saw %+v", m)
	}

	// The fusion takes it all, and gives each detection one entity.
	e := fusion.NewEngine(fusion.DefaultConfig(), fusion.Trained(), fusion.Physics())
	r.Fuse(t.Context(), e, pts, nil)
	is, was := ScoreIdentity(r.Pairs(Entities(e))), ScoreIdentity(r.Pairs(Sources(pts)))
	t.Logf("tracker %v", was)
	t.Logf("fused   %v", is)
	if is.F1 < was.F1+0.05 {
		t.Errorf("identity F1 went from %.3f to %.3f only", was.F1, is.F1)
	}
	for x := range e.Graph.Entities {
		for _, n := range x.Nodes {
			if n.Piece != nil && len(n.Piece.Hits) == 0 {
				t.Fatalf("%s is empty and still in %s", n.ID, x.ID)
			}
		}
	}
	for _, v := range e.IDs.News() {
		if v.Status == feed.EntityOpen && v.Entity == nil {
			t.Errorf("%s is open without an entity", v.ID)
		}
	}
}

// unsureOnly is Unsure without the count.
func (m Mind) unsureOnly(pts []feedtracker.Point) []feedtracker.Point {
	o, _ := m.Unsure(pts)
	return o
}
