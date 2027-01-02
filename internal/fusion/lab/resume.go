package lab

import (
	"context"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Position is how far a replay has come: the next file of the recording and
// the next track point to give to the fusion.
type Position struct{ Item, Point int }

// FuseFrom replays as Fuse does, but from a position, and stops after any file
// for which stop says so. It returns where it stopped, and whether it went to
// the end, where it runs the last round as Fuse does. A snapshot taken where it
// stopped and replayed from that position must go on as if it never stopped.
func (r *Recording) FuseFrom(ctx context.Context, e *fusion.Engine, points []feedtracker.Point, at Position, stop func() bool) (Position, bool) {
	j := at.Point
	for i := at.Item; i < len(r.Items); i++ {
		if ctx.Err() != nil {
			return Position{i, j}, false
		}
		ms := r.Items[i].Header().Available.UnixMilli()
		for ; j < len(points) && points[j].Issued < ms; j++ {
			e.Add(&points[j].TrackPoint)
		}
		e.Add(r.Items[i].Value())
		if stop != nil && stop() {
			return Position{i + 1, j}, false
		}
	}
	for ; j < len(points); j++ {
		e.Add(&points[j].TrackPoint)
	}
	e.Round()
	return Position{len(r.Items), j}, true
}
