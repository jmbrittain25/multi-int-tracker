package lab

import (
	"math"
	"slices"
	"sort"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// PassGap is how long a sensor may see nothing before its next detection
// starts another pass, in seconds.
const PassGap = 300

// Looks writes every radar detection of a recording as a row of arrays, with
// the truth and, if points is not nil, the track of the tracker that took it: for
// training and measuring extractors of features in Python. docs/fusion/MULTILOOK.md
// lists the arrays.
func (r *Recording) Looks(points []feedtracker.Point) *NPZ {
	var dets []*feed.Detection
	var items []*Item
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil {
			dets = append(dets, d)
			items = append(items, &r.Items[i])
		}
	}
	n := len(dets)
	z := NewNPZ()

	// Names that rows point into.
	index := func() (func(string) int32, func() []string) {
		m := map[string]int32{}
		var all []string
		return func(s string) int32 {
				if i, ok := m[s]; ok {
					return i
				}
				m[s] = int32(len(all))
				all = append(all, s)
				return m[s]
			}, func() []string {
				return all
			}
	}
	sensorOf, sensors := index()
	dwellOf, _ := index()
	noteOf, notes := index()
	polOf, pols := index()
	noteOf("")

	classIndex := map[string]int16{}
	var classNames []string
	var classDomain []int8
	for i, c := range class.All {
		classIndex[c.ID] = int16(i)
		classNames = append(classNames, c.ID)
		classDomain = append(classDomain, int8(c.Kind)-1)
	}
	var entityNames []string
	for id := range r.Beings {
		entityNames = append(entityNames, id)
	}
	sort.Strings(entityNames)
	entityIndex := map[string]int32{}
	eClass := make([]int16, len(entityNames))
	eLen, eWid, eHgt := make([]float32, len(entityNames)), make([]float32, len(entityNames)), make([]float32, len(entityNames))
	for i, id := range entityNames {
		b := r.Beings[id]
		entityIndex[id] = int32(i)
		c, ok := classIndex[b.Class]
		if !ok {
			c = -1
		}
		eClass[i], eLen[i], eWid[i], eHgt[i] = c, float32(b.Length), float32(b.Width), float32(b.Height)
	}

	ids := make([]string, n)
	t, avail := make([]float64, n), make([]float64, n)
	sensor, dwell, pass := make([]int32, n), make([]int32, n), make([]int32, n)
	mode, pol := make([]int8, n), make([]int8, n)
	lon, lat, alt := make([]float64, n), make([]float64, n), make([]float64, n)
	f32 := map[string][]float32{}
	col := func(name string) []float32 {
		if f32[name] == nil {
			f32[name] = make([]float32, n)
		}
		return f32[name]
	}
	start := make([]int64, n+1)
	var profile []float32
	entity, track := make([]int32, n), make([]int32, n)
	nEnt, domain := make([]int8, n), make([]int8, n)
	note, trueClass := make([]int16, n), make([]int16, n)
	noise := make([]bool, n)

	for i, d := range dets {
		ids[i] = d.ID
		t[i], avail[i] = seconds(d.Collected), seconds(d.Available)
		sensor[i], dwell[i] = sensorOf(d.Sensor), dwellOf(d.Dwell)
		mode[i] = int8(wire.ParseKind(d.Mode)) - 1
		pol[i] = int8(polOf(d.Polarization))
		lon[i], lat[i], alt[i] = d.Position.Lon, d.Position.Lat, d.Position.Alt
		for name, v := range map[string]float64{
			"range_m": d.Range, "range_sigma_m": d.RangeSigma, "cross_range_sigma_m": d.CrossSigma,
			"range_rate_mps": d.RangeRate, "range_rate_sigma_mps": d.RateSigma, "snr_db": d.SNR,
			"rcs_dbsm": d.RCS, "rcs_sigma_db": d.RCSSigma, "grazing_deg": d.Grazing,
			"bearing_to_radar_deg": d.LookBearing, "frequency_hz": d.Frequency, "dwell_s": d.DwellSeconds,
			"pfa": d.FalseAlarmPFA, "bandwidth_hz": d.HRR.Bandwidth, "resolution_m": d.HRR.Resolution,
			"bin_m": d.HRR.BinSpacing, "ref_bin": d.HRR.RefBin, "noise_dbsm": d.HRR.Noise,
		} {
			col(name)[i] = float32(v)
		}
		profile = append(profile, d.HRR.Profile...)
		start[i+1] = int64(len(profile))

		it := items[i]
		note[i] = int16(noteOf(it.Note))
		nEnt[i] = int8(min(len(it.Entities), 127))
		entity[i], trueClass[i], domain[i] = -1, -1, -1
		nan := float32(math.NaN())
		for _, c := range []string{"true_length_m", "true_width_m", "true_height_m", "true_heading_deg", "true_speed_mps", "true_aspect_deg"} {
			col(c)[i] = nan
		}
		if len(it.Entities) == 0 {
			noise[i] = true
			continue
		}
		b := r.Beings[it.Entities[0]]
		if b == nil {
			continue
		}
		entity[i] = entityIndex[it.Entities[0]]
		if c, ok := classIndex[b.Class]; ok {
			trueClass[i] = c
		}
		col("true_length_m")[i], col("true_width_m")[i], col("true_height_m")[i] = float32(b.Length), float32(b.Width), float32(b.Height)
		if ve, vn, dom, ok := r.velocity(b, t[i]); ok {
			domain[i] = int8(dom) - 1
			speed := math.Hypot(ve, vn)
			col("true_speed_mps")[i] = float32(speed)
			if speed > 0.3 {
				h := math.Mod(math.Atan2(ve, vn)/geo.Deg+360, 360)
				col("true_heading_deg")[i] = float32(h)
				col("true_aspect_deg")[i] = float32(math.Mod(d.LookBearing-h+720, 360))
			}
		}
	}

	// Passes: each sensor's detections in time, cut where it saw nothing for a while.
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		if sensor[a] != sensor[b] {
			return int(sensor[a] - sensor[b])
		}
		switch {
		case t[a] < t[b]:
			return -1
		case t[a] > t[b]:
			return 1
		}
		return 0
	})
	next := int32(-1)
	for k, i := range order {
		if k == 0 || sensor[order[k-1]] != sensor[i] || t[i]-t[order[k-1]] > PassGap {
			next++
		}
		pass[i] = next
	}

	// The tracker's view: which track took each detection, and its motion then.
	for _, c := range []string{"track_course_deg", "track_course_sigma_deg", "track_speed_mps", "est_aspect_deg"} {
		v := col(c)
		for i := range v {
			v[i] = float32(math.NaN())
		}
	}
	trackOf, tracks := index()
	for i := range track {
		track[i] = -1
	}
	if points != nil {
		owner := Sources(points)
		row := make(map[string]int, n)
		for i, id := range ids {
			row[id] = i
		}
		done := make([]bool, n)
		for p := range points {
			pt := &points[p]
			for _, s := range pt.Sources {
				i, ok := row[s]
				if !ok || done[i] || owner[s] != pt.ID {
					continue
				}
				done[i] = true
				track[i] = trackOf(pt.ID)
				course, sigma, speed := courseOf(&pt.State)
				col("track_speed_mps")[i] = float32(speed)
				if speed > 0.3 {
					col("track_course_deg")[i] = float32(course)
					col("track_course_sigma_deg")[i] = float32(sigma)
					col("est_aspect_deg")[i] = float32(math.Mod(float64(col("bearing_to_radar_deg")[i])-course+720, 360))
				}
			}
		}
	}

	z.Strings("id", ids)
	z.F64("t", t)
	z.F64("available", avail)
	z.I32("sensor", sensor)
	z.Strings("sensor_names", sensors())
	z.I32("dwell", dwell)
	z.I32("pass", pass)
	z.I8("mode", mode)
	z.I8("pol", pol)
	z.Strings("pol_names", pols())
	z.F64("lon", lon)
	z.F64("lat", lat)
	z.F64("alt", alt)
	for name, v := range f32 {
		z.F32(name, v)
	}
	z.I64("prof_start", start)
	z.F32("profile", profile)
	z.I32("entity", entity)
	z.I8("n_entities", nEnt)
	z.Bool("noise", noise)
	z.I16("note", note)
	z.Strings("note_names", notes())
	z.I16("true_class", trueClass)
	z.I8("true_domain", domain)
	z.I32("track", track)
	z.Strings("track_names", tracks())
	z.Strings("entity_names", entityNames)
	z.I16("entity_class", eClass)
	z.F32("entity_length_m", eLen)
	z.F32("entity_width_m", eWid)
	z.F32("entity_height_m", eHgt)
	z.Strings("class_names", classNames)
	z.I8("class_domain", classDomain)
	return z
}

// velocity is the true velocity east and north at a time, between the minutes.
func (r *Recording) velocity(b *Being, t float64) (ve, vn float64, domain uint8, ok bool) {
	x := (t - float64(r.Start.Unix())) / 60
	i := int(x)
	if x < 0 || i+1 >= len(b.States) {
		return 0, 0, 0, false
	}
	f := x - float64(i)
	a, c := &b.States[i], &b.States[i+1]
	if a.Away || c.Away {
		return 0, 0, 0, false
	}
	// The derivative of the cubic that At follows.
	de, dn := geo.Offset(a.Lon, a.Lat, c.Lon, c.Lat)
	h := func(d, v0, v1 float64) float64 {
		return (d*(6*f-6*f*f) + 60*v0*(1-4*f+3*f*f) + 60*v1*(3*f*f-2*f)) / 60
	}
	ve, vn = h(de, float64(a.VE), float64(c.VE)), h(dn, float64(a.VN), float64(c.VN))
	domain = a.Domain
	if f > 0.5 {
		domain = c.Domain
	}
	return ve, vn, domain, true
}

// courseOf is the course in degrees from north, its one sigma and the speed of
// a track's state, whose velocity is in earth-centred axes.
func courseOf(s *wire.State) (course, sigma, speed float64) {
	r := geo.ENU(s.Lon, s.Lat)
	var v [3]float64
	for i := range 3 {
		for j := range 3 {
			v[i] += r[i][j] * float64(s.Vel[j])
		}
	}
	speed = math.Hypot(v[0], v[1])
	course = math.Mod(math.Atan2(v[0], v[1])/geo.Deg+360, 360)
	c := s.Cov
	cov := geo.Cov3{float64(c[15]), float64(c[16]), float64(c[17]), float64(c[18]), float64(c[19]), float64(c[20])}.Rotate(&r)
	sigma = 180.0
	if speed > 0 {
		sigma = min(180, math.Sqrt(max((cov[0]+cov[3])/2, 0))/speed/geo.Deg)
	}
	return course, sigma, speed
}

func seconds(t time.Time) float64 { return float64(t.UnixMilli()) / 1000 }
