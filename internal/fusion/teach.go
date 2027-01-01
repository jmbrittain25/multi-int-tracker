package fusion

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"slices"
)

// While the fusion runs, entities that say what they are teach the library: the
// detections of their pieces are looks with a label. The library in use does
// not change during a run, so that a run can be repeated; what was learned is
// kept as a Study, and `fusion library -teach` makes the next version of the
// library from the studies of one or more runs. Trackers and fusion then load
// it when they start again.

// Teach makes the fusion gather labelled looks into s. A piece is taught once,
// when no more hits will come to it, with the class that its entity's self
// reports state at that time.
func (e *Engine) Teach(s *Study) { e.teach = s }

// Study is what was taught so far, or nil.
func (e *Engine) Study() *Study { return e.teach }

// teachPiece is called before the profiles of a finished piece are let go.
func (e *Engine) teachPiece(p *Piece) {
	n := e.nodes[p]
	if n == nil || n.ent == nil || n.ent.Stream == nil || len(p.Path) != len(p.Hits) {
		return
	}
	class := n.ent.Stream.Stated(e.Learned.Prior())
	for i, h := range p.Hits {
		if h.raw != nil {
			k := &p.Path[i]
			e.teach.See(h.raw, k.Course(), k.CourseDoubt(), class, 0.5)
		}
	}
}

// studyFile is how a Study is kept: its sums by bandwidth and class name, so
// that they can teach any library of the same layout.
type studyFile struct {
	Format     int
	Library    string // that the fusion used when the labels were made
	Bandwidths []float64
	Classes    []string
	Seen       float64
	Pages      [][]storedSum // by bandwidth and class, then elevation and side
}

type storedSum struct {
	N, M, M2 float64
	Shape    []float64
}

// Encode keeps what was taught.
func (s *Study) Encode() ([]byte, error) {
	f := studyFile{Format: LibraryFormat, Library: s.libs.ID(), Classes: classNames(), Seen: s.Seen}
	for n, lib := range s.libs.Sets {
		f.Bandwidths = append(f.Bandwidths, lib.Bandwidth)
		var by []storedSum
		for c := range Classes[:len(Classes)-1] {
			for e := range elBins {
				for a := range azBins {
					q := &s.sums[n][c][e][a]
					x := storedSum{N: q.n, M: q.m, M2: q.m2}
					if q.n > 0 {
						x.Shape = slices.Clone(q.shape[:])
					}
					by = append(by, x)
				}
			}
		}
		f.Pages = append(f.Pages, by)
	}
	var b bytes.Buffer
	err := gob.NewEncoder(&b).Encode(&f)
	return b.Bytes(), err
}

// Add takes in a kept study: the sums of looks of another run, or another part
// of the area. Bandwidths are matched to the nearest, and classes by name.
func (s *Study) Add(b []byte) error {
	var f studyFile
	if err := gob.NewDecoder(bytes.NewReader(b)).Decode(&f); err != nil {
		return fmt.Errorf("reading a study: %w", err)
	}
	if f.Format != LibraryFormat {
		return fmt.Errorf("a study of format %d, not %d", f.Format, LibraryFormat)
	}
	per := elBins * azBins
	for k, bw := range f.Bandwidths {
		lib := s.libs.For(bw)
		n := slices.Index(s.libs.Sets, lib)
		if len(f.Pages[k]) != per*len(f.Classes) {
			return fmt.Errorf("a study with %d pages for %d classes", len(f.Pages[k]), len(f.Classes))
		}
		for i, name := range f.Classes {
			c, ok := classIdx[name]
			if !ok || Classes[c].ID == Other {
				continue
			}
			for e := range elBins {
				for a := range azBins {
					x := &f.Pages[k][i*per+e*azBins+a]
					q := &s.sums[n][c][e][a]
					q.n, q.m, q.m2 = q.n+x.N, q.m+x.M, q.m2+x.M2
					for j := range min(len(x.Shape), posBins) {
						q.shape[j] += x.Shape[j]
					}
				}
			}
		}
	}
	s.Seen += f.Seen
	return nil
}
