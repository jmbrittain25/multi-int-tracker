package lab

import (
	"bufio"
	"compress/gzip"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
	"github.com/jmbrittain25/multi-int-tracker/internal/hotstate"
)

// This file is for the study of RCS and length on the hot path
// (docs/hotpath/RCS.md): the true geometry of every detection of one entity, so
// that looks of the same entity can be compared by how far apart they were in
// time, in aspect and in grazing angle.

// Geometry is what the truth says of one detection of one entity.
type Geometry struct {
	Entity  string
	Class   string
	Length  float64 // metres, of the entity
	Width   float64
	Height  float64
	Heading float64 // degrees from north, true
	Speed   float64 // m/s over the ground
	// Aspect is the angle between the heading and the line from the target to
	// the radar, folded to [0, 180]: 0 is looking at the bow.
	Aspect float64
	// Side is +1 if the radar is on the right side, -1 if on the left.
	Side float64
	// Extent is the true length along the line of sight, from the box of the
	// entity: L|cos az cos el| + W|sin az cos el| + H sin el.
	Extent float64
	OK     bool // the entity was in the region, with a state on both sides
}

// GeometryOf works out the geometry of a detection from the truth, for its first
// entity. It is not OK for false detections and for entities outside the region.
func (r *Recording) GeometryOf(it *Item) Geometry {
	var g Geometry
	d := it.Detection
	if d == nil || len(it.Entities) == 0 {
		return g
	}
	b := r.Beings[it.Entities[0]]
	if b == nil {
		return g
	}
	g.Entity, g.Class, g.Length, g.Width, g.Height = b.ID, b.Class, b.Length, b.Width, b.Height
	t := d.Collected.Sub(r.Start).Minutes()
	i := int(math.Floor(t))
	if i < 0 || i+1 >= len(b.States) || b.States[i].Away || b.States[i+1].Away {
		return g
	}
	f := t - float64(i)
	s0, s1 := &b.States[i], &b.States[i+1]
	ve := (1-f)*float64(s0.VE) + f*float64(s1.VE)
	vn := (1-f)*float64(s0.VN) + f*float64(s1.VN)
	g.Speed = math.Hypot(ve, vn)
	g.Heading = math.Mod(math.Atan2(ve, vn)*180/math.Pi+360, 360)
	rel := math.Mod(d.LookBearing-g.Heading+720, 360)
	g.Aspect, g.Side = rel, 1
	if rel > 180 {
		g.Aspect, g.Side = 360-rel, -1
	}
	sa, ca := math.Sincos(g.Aspect * math.Pi / 180)
	se, ce := math.Sincos(math.Max(0, d.Grazing) * math.Pi / 180)
	g.Extent = g.Length*math.Abs(ca)*ce + g.Width*math.Abs(sa)*ce + g.Height*se
	g.OK = true
	return g
}

// WriteLooks writes one line for each detection of one entity, with its truth
// and what the attributes read from it at the true course, as gzipped CSV, for
// docs/hotpath/rcs_pairs.py. extra, if not nil, adds columns: its names, and
// the values for a detection at the true course (radians, as the tracker gives
// courses) and the true aspect in degrees.
func (r *Recording) WriteLooks(path string, extra func() ([]string, func(d *feed.Detection, course, aspect float64) []float64)) (int, error) {
	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	z := gzip.NewWriter(f)
	w := bufio.NewWriter(z)
	cols := []string{"id", "t", "entity", "class", "kind", "length", "width", "height", "mode", "sensor", "lon", "lat", "snr", "rcs", "rcs_sigma",
		"grazing", "bearing", "heading", "speed", "aspect", "side", "true_extent", "ext", "ext_sd", "seen", "bins", "res", "n_entities", "range_rate"}
	var more []string
	var values func(d *feed.Detection, course, aspect float64) []float64
	if extra != nil {
		more, values = extra()
		cols = append(cols, more...)
	}
	for i, c := range cols {
		if i > 0 {
			w.WriteByte(',')
		}
		w.WriteString(c)
	}
	w.WriteByte('\n')
	n := 0
	num := func(v float64, prec int) {
		w.WriteByte(',')
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return
		}
		w.WriteString(strconv.FormatFloat(v, 'f', prec, 64))
	}
	for i := range r.Items {
		it := &r.Items[i]
		d := it.Detection
		if d == nil {
			continue
		}
		g := r.GeometryOf(it)
		if !g.OK {
			continue
		}
		course := g.Heading * math.Pi / 180
		ext, sd, seen, ok := fusion.Extent(d, course, 0.02)
		if !ok {
			ext, sd, seen = math.NaN(), math.NaN(), math.NaN()
		}
		kind := ""
		if c := class.Get(g.Class); c != nil {
			kind = c.Kind.String()
		}
		fmt.Fprintf(w, "%s,%.3f,%s,%s,%s", d.ID, float64(d.Collected.UnixMilli())/1000-float64(r.Start.Unix()), g.Entity, g.Class, kind)
		num(g.Length, 2)
		num(g.Width, 2)
		num(g.Height, 2)
		fmt.Fprintf(w, ",%s,%s", d.Mode, d.Sensor)
		num(d.Position.Lon, 6)
		num(d.Position.Lat, 6)
		num(d.SNR, 2)
		num(d.RCS, 3)
		num(d.RCSSigma, 3)
		num(d.Grazing, 3)
		num(d.LookBearing, 3)
		num(g.Heading, 3)
		num(g.Speed, 3)
		num(g.Aspect, 3)
		num(g.Side, 0)
		num(g.Extent, 3)
		num(ext, 3)
		num(sd, 4)
		num(seen, 4)
		num(float64(len(d.HRR.Profile)), 0)
		num(d.HRR.Resolution, 3)
		num(float64(len(it.Entities)), 0)
		num(d.RangeRate, 3)
		if values != nil {
			for _, v := range values(d, course, g.Aspect) {
				num(v, 4)
			}
		}
		w.WriteByte('\n')
		n++
	}
	if err := w.Flush(); err != nil {
		return n, err
	}
	if err := z.Close(); err != nil {
		return n, err
	}
	return n, f.Close()
}

// Harshen makes the RCS of every detection harsher, in place, before tracker
// and fusion see it (see hotstate.Harsh). Detections of an entity get the
// function of their true side and grazing angle; false ones only the offset of
// their satellite and the fluctuation of a look. It gives one sigma of what was
// added, over the detections of entities.
func (r *Recording) Harshen(h *hotstate.Harsh) float64 {
	if h == nil {
		return 0
	}
	a := h.Applier()
	var n, s, s2 float64
	for i := range r.Items {
		it := &r.Items[i]
		d := it.Detection
		if d == nil {
			continue
		}
		g := r.GeometryOf(it)
		if !g.OK {
			a.Apply(d, "", 0, 0)
			continue
		}
		az := g.Aspect
		if g.Side < 0 {
			az = 360 - az
		}
		v := a.Apply(d, g.Entity, az, d.Grazing)
		n, s, s2 = n+1, s+v, s2+v*v
	}
	if n == 0 {
		return 0
	}
	return math.Sqrt(max(s2/n-(s/n)*(s/n), 0))
}
