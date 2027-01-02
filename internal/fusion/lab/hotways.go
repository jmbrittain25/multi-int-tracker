package lab

import (
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/hotstate"
)

// The ways of internal/hotstate (docs/hotpath/RCS.md) are hot ways of the trade
// study (fusion eval -hot) and features of the hot-path harness (fusion
// hotpath).
func init() {
	for _, w := range hotstate.Ways {
		HotWays = append(HotWays, w)
		HotFeatures[w] = func() feedtracker.Features {
			f, err := hotstate.New(w)
			if err != nil {
				panic(err)
			}
			return f
		}
	}
}

// DropBefore leaves out all that was delivered in the first part of the
// recording, so that a later window can be replayed alone. The truth stays as
// it was: times still count from Start.
func (r *Recording) DropBefore(part time.Duration) {
	from := r.Start.Add(part)
	i := 0
	for i < len(r.Items) && r.Items[i].Header().Available.Before(from) {
		i++
	}
	r.Items = r.Items[i:]
}
