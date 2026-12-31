package lab

import (
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
)

// Kinematic runs the stand-in for the low-latency tracker over the detections
// of a recording, without any features.
func (r *Recording) Kinematic() []feedtracker.Point {
	return r.Track(Tracking{Mode: feedtracker.NoFeatures})
}

// Pairs lists entity and identity of each detection, for ScoreIdentity.
func (r *Recording) Pairs(identity map[string]string) [][2]string {
	var o [][2]string
	for i := range r.Items {
		it := &r.Items[i]
		if it.Detection == nil {
			continue
		}
		e := ""
		if len(it.Entities) > 0 {
			e = it.Entities[0]
		}
		o = append(o, [2]string{e, identity[it.Detection.ID]})
	}
	return o
}

// Sources maps each detection to the track that used it: the newest point
// that names it, unless that track withdrew it later.
func Sources(points []feedtracker.Point) map[string]string {
	o := map[string]string{}
	for i := range points {
		for _, s := range points[i].Withdrawn {
			if o[s] == points[i].ID {
				delete(o, s)
			}
		}
		for _, s := range points[i].Sources {
			o[s] = points[i].ID
		}
	}
	return o
}
