package mht

import (
	"strings"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// scan is one radar look: the detections of one dwell in one search mode.
type scan struct {
	key  string
	t    float64 // when it was measured
	last float64 // availability of its newest detection
	mode string
	plat geo.Vec3 // where the radar was
	dets []*det
	seq  int
}

// det is one detection.
type det struct {
	d        *feed.Detection
	obs      *feedtracker.Observation
	t        float64
	lon, lat float64
	seq      int  // of its scan
	decided  bool // which track it belongs to is final
	fa       float64
	newGain  float64 // log likelihood ratio of a new thing against a false alarm
	noise    float64 // log likelihood ratio of a target against noise, from the gate
	ghost    bool    // the echo of an aircraft on the ground: never a new thing
}

// tree is one potential target, born from a detection. Its id is that of the
// track in the output.
type tree struct {
	id   string
	born float64
	out  output
}

func treeID(d *feed.Detection) string {
	_, rest, ok := strings.Cut(d.ID, "-")
	if !ok {
		rest = d.ID
	}
	return "T" + rest
}

// node is one history of a tree: a leaf while some hypothesis holds it. Nodes do
// not change once made, so hypotheses share them.
type node struct {
	id     int
	tree   *tree
	parent *node // the node of the previous detection; nil at the root or once that is final
	det    *det  // nil for a look that missed it
	est    feedtracker.Estimate
	feat   feedtracker.FeatureState
	// llr is the log likelihood ratio of the history against false alarms;
	// support that against new things, which confirmation asks for as well.
	llr, support float64
	hits         int
	last         float64 // when its newest detection was measured
	confirmed    bool
	ended        bool  // the thing went away: the history is over
	end          *node // the leaf that ends this one
	kind         wire.Kind
	lon, lat     float64 // where the belief is, at its time
	sigma, vmax  float64

	checked int // scan in which it was last looked at
	made    int // scan in which kids were made
	kids    []kid
}

type kid struct {
	det *det // nil for a miss
	n   *node
}

// hit is the node of the latest detection.
func (n *node) hit() *node {
	if n.det == nil {
		return n.parent
	}
	return n
}

// undecided calls f for each detection of the history that is not final yet,
// newest first.
func (n *node) undecided(f func(*det)) {
	for h := n.hit(); h != nil && !h.det.decided; h = h.parent {
		f(h.det)
	}
}

func (n *node) summarise() {
	n.lon, n.lat, n.sigma = n.est.Place()
	n.kind = n.est.Kind()
	n.vmax = feedtracker.Vmax(n.kind)
}

// hyp is one global hypothesis of a cluster: a leaf for each tree that it holds.
type hyp struct {
	score  float64
	leaves []*node // by the index of the tree in its cluster; nil if it holds none
}

func (h *hyp) leaf(i int) *node {
	if i < len(h.leaves) {
		return h.leaves[i]
	}
	return nil
}

func (h *hyp) rescore() {
	h.score = 0
	for _, l := range h.leaves {
		if l != nil {
			h.score += l.llr
		}
	}
}

// cluster is a set of trees that compete for detections, with its best
// hypotheses, best first.
type cluster struct {
	id    int
	trees []*tree
	hyps  []*hyp
	scans []*part // with detections that are not final yet, oldest first
	dead  bool
}

// part is what of one scan belongs to a cluster.
type part struct {
	seq  int
	t    float64
	dets []*det
}
