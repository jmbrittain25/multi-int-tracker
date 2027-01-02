package fusion

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Extent is what the attributes read from the profile of one detection: the
// extent along the line of sight in metres, one sigma of its log, and the share
// of the length that the line of sight sees at the given course (radians from
// north, with sigma). ok is false when the profile shows nothing above noise.
// The length is then about ext / seen.
func Extent(d *feed.Detection, course, sigma float64) (ext, logSD, seen float64, ok bool) {
	var a Attributes
	a.RCSNoise = 5
	z := a.look(d, course, sigma)
	if !z.hasExtent {
		return 0, 0, 0, false
	}
	return math.Exp(z.ext), z.extSD, math.Exp(z.seen), true
}
