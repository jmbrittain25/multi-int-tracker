package fusion

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// TrackFeatures is the evidence of the fusion as a part of the state of a
// tracker: an example of what a low-latency tracker can do by itself. It knows
// radar only, and needs nothing from the fusion while it runs.
type TrackFeatures struct {
	Libs   Libraries
	Tune   Tune
	Weight float64 // of a comparison, against the tracker's kinematic score
	Least  float64 // limits of a comparison: features advise, kinematics decide
	Most   float64
	prior  Evidence
}

// NewTrackFeatures has weight and limits chosen on the training day. They are wider
// than those of the hook, since the tracker feels them at once and can recover.
func NewTrackFeatures(l *Learned, libs Libraries) *TrackFeatures {
	return &TrackFeatures{libs, l.Tune, 1, -12, 6, l.Prior()}
}

// Library is the ID of the library that the states compare with.
func (f *TrackFeatures) Library() string { return f.Libs.ID() }

// New is the state of a track that begins.
func (f *TrackFeatures) New() feedtracker.FeatureState {
	return &trackState{f: f, looks: NewEvidence(), ground: NewEvidence(), sides: map[int]int{}}
}

// trackState is what a track remembers: two short lists of numbers that detections
// add to, and how many looks came from each side.
type trackState struct {
	f      *TrackFeatures
	looks  Evidence // of strength and profile
	ground Evidence // of terrain and search mode
	places int
	sides  map[int]int
	// The last look compared, since the tracker takes a detection right after it
	// compared it.
	last struct {
		d      *feed.Detection
		course float64
		l      Look
		z      Evidence
	}
}

// evidence is the state as one log likelihood for each cell.
func (s *trackState) evidence() Evidence {
	e := NewEvidence()
	if n := float64(len(s.sides)); n > 0 {
		e.Add(s.looks, effective(n, s.f.Tune.Across)/n)
	}
	if n := float64(s.places); n > 0 {
		e.Add(s.ground, effective(n, 0.3)/n)
	}
	return e
}

func (s *trackState) look(d *feed.Detection, course, sigma float64) (Look, Evidence) {
	if c := &s.last; c.d == d && c.course == course && c.z != nil {
		return c.l, c.z
	}
	l := Prepare(d, course, math.Min(sigma, 2))
	z := s.f.Libs.For(d.HRR.Bandwidth).Evidence(&l, s.f.Tune.HRRTrust)
	s.last.d, s.last.course, s.last.l, s.last.z = d, course, l, z
	return l, z
}

func (s *trackState) Compare(d *feed.Detection, course, sigma float64) float64 {
	if len(s.sides) == 0 {
		return 0
	}
	_, z := s.look(d, course, sigma)
	e, p := s.evidence(), s.f.prior
	return clamp(s.f.Weight*(logSum(sum(e, z), p)-logSum(e, p)-logSum(z, p)), s.f.Least, s.f.Most)
}

func (s *trackState) Take(d *feed.Detection, course, sigma float64) {
	l, z := s.look(d, course, sigma)
	k := int(l.Az/s.f.Tune.SideDeg) + 1000*int(l.El/15)
	// Looks from one side repeat each other: each says less than the one before.
	n := float64(s.sides[k])
	s.looks.Add(z, effective(n+1, s.f.Tune.Repeat)-effective(n, s.f.Tune.Repeat))
	s.sides[k]++
	s.places++
	if wire.ParseKind(d.Mode) == wire.Air {
		s.ground.Add(modeEvidence(1), 1)
		return
	}
	c := d.Position.ENU()
	s.ground.Add(TerrainEvidence(Water(d.Position.Lon, d.Position.Lat, [3]float64{c[0] + 4, c[1], c[3] + 4})), 1)
	s.ground.Add(modeEvidence(0), 1)
}

func (s *trackState) Alike(o feedtracker.FeatureState) float64 {
	b, ok := o.(*trackState)
	if !ok {
		return 0
	}
	return clamp(s.f.Weight*Same(s.evidence(), b.evidence(), s.f.prior), s.f.Least, s.f.Most)
}

func (s *trackState) Join(o feedtracker.FeatureState) {
	b, ok := o.(*trackState)
	if !ok {
		return
	}
	s.looks.Add(b.looks, 1)
	s.ground.Add(b.ground, 1)
	s.places += b.places
	for k, n := range b.sides {
		s.sides[k] += n
	}
}

func (s *trackState) Say() ([]feed.Guess, float64, float64) {
	b := s.evidence().Beliefs(s.f.prior)
	return b.Guesses(), round(b.Length, 1), round(b.Sigma, 1)
}

// MarshalBinary is the state as it goes to another process at a handoff: the
// two lists as float32, the number of places, and the looks of each side. The
// library is not in it; both processes must load the same one.
func (s *trackState) MarshalBinary() ([]byte, error) {
	b := make([]byte, 0, 8*len(s.looks)+8+6*len(s.sides))
	for _, e := range [2]Evidence{s.looks, s.ground} {
		for _, v := range e {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(v)))
		}
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(s.places))
	b = binary.LittleEndian.AppendUint32(b, uint32(len(s.sides)))
	for _, k := range keys(s.sides) {
		b = binary.LittleEndian.AppendUint32(b, uint32(int32(k)))
		b = binary.LittleEndian.AppendUint16(b, uint16(min(s.sides[k], math.MaxUint16)))
	}
	return b, nil
}

// Receive takes a state back from another process.
func (f *TrackFeatures) Receive(b []byte) (feedtracker.FeatureState, error) {
	s := f.New().(*trackState)
	n := len(s.looks)
	if len(b) < 8*n+8 {
		return nil, fmt.Errorf("a state of features of %d bytes, too short", len(b))
	}
	for i := range 2 * n {
		v := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		if i < n {
			s.looks[i] = v
		} else {
			s.ground[i-n] = v
		}
	}
	b = b[8*n:]
	s.places = int(binary.LittleEndian.Uint32(b))
	k := int(binary.LittleEndian.Uint32(b[4:]))
	if b = b[8:]; len(b) != 6*k {
		return nil, fmt.Errorf("a state of features with %d sides in %d bytes", k, len(b))
	}
	for i := range k {
		s.sides[int(int32(binary.LittleEndian.Uint32(b[6*i:])))] = int(binary.LittleEndian.Uint16(b[6*i+4:]))
	}
	return s, nil
}

// Clone copies the state, for the branches of a tracker that keeps several
// hypotheses.
func (s *trackState) Clone() feedtracker.FeatureState {
	o := &trackState{f: s.f, looks: append(Evidence(nil), s.looks...), ground: append(Evidence(nil), s.ground...), places: s.places, sides: make(map[int]int, len(s.sides))}
	for k, v := range s.sides {
		o.sides[k] = v
	}
	o.last = s.last
	return o
}
