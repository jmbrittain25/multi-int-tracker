package lab

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sort"
	"sync"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// LookTable is a file of `fusion looks`, ready to be read as sets of looks.
type LookTable struct {
	N         int
	Looks     []multi.Look // by row; Power is filled on demand by Look
	Noise     []bool
	Entity    []int
	Mode      []int
	Course    []float64
	Bearing   []float64
	profile   []float32
	start     []int
	EntityCls []int // by entity, index into class.All
}

// ReadLooks reads a file that `fusion looks` wrote.
func ReadLooks(path string) (*LookTable, error) {
	z, err := ReadNPZ(path)
	if err != nil {
		return nil, err
	}
	for _, k := range []string{"t", "est_aspect_deg", "profile", "prof_start", "noise_dbsm", "entity", "noise"} {
		if z[k] == nil {
			return nil, fmt.Errorf("%s: no %s", path, k)
		}
	}
	f := func(k string) []float64 { return z[k].Floats() }
	t := f("t")
	n := len(t)
	lt := &LookTable{N: n, Looks: make([]multi.Look, n)}
	ids, sensors := z["id"].Strings(), z["sensor_names"].Strings()
	sensor, dwell, mode := z["sensor"].Ints(), z["dwell"].Ints(), z["mode"].Ints()
	aspect, sigma := f("est_aspect_deg"), f("track_course_sigma_deg")
	graz, bw, bin, res, noise := f("grazing_deg"), f("bandwidth_hz"), f("bin_m"), f("resolution_m"), f("noise_dbsm")
	ref, rcs, rcsSD, snr := f("ref_bin"), f("rcs_dbsm"), f("rcs_sigma_db"), f("snr_db")
	rate, rateSD, lon, lat := f("range_rate_mps"), f("range_rate_sigma_mps"), f("lon"), f("lat")
	modes := []string{"ground", "maritime", "air"}
	for i := range n {
		m := ""
		if mode[i] >= 0 && mode[i] < 3 {
			m = modes[mode[i]]
		}
		lt.Looks[i] = multi.Look{
			ID: ids[i], T: t[i], Sensor: sensors[sensor[i]], Dwell: fmt.Sprint(dwell[i]),
			Aspect: aspect[i], AspectSigma: sigma[i], Grazing: graz[i], Bandwidth: bw[i], Bin: bin[i],
			Resolution: res[i], Noise: math.Pow(10, noise[i]/10), RefBin: ref[i], RCS: rcs[i], RCSSigma: rcsSD[i],
			SNR: snr[i], RangeRate: rate[i], RateSigma: rateSD[i], Mode: m, Lon: lon[i], Lat: lat[i],
		}
	}
	lt.profile = z["profile"].Float32s()
	lt.start = z["prof_start"].Ints()
	nb := z["noise"].Floats()
	lt.Noise = make([]bool, n)
	for i, v := range nb {
		lt.Noise[i] = v != 0
	}
	lt.Entity, lt.Mode = z["entity"].Ints(), mode
	lt.Course, lt.Bearing = f("track_course_deg"), f("bearing_to_radar_deg")
	lt.EntityCls = z["entity_class"].Ints()
	return lt, nil
}

// Look is row i with its power, in m².
func (lt *LookTable) Look(i int) multi.Look {
	l := lt.Looks[i]
	p := lt.profile[lt.start[i]:lt.start[i+1]]
	l.Power = make([]float64, len(p))
	for k, v := range p {
		l.Power[k] = math.Pow(10, float64(v)/10)
	}
	return l
}

// Groups is a file of scripts/multilook/groups.py.
type Groups struct {
	Start, Rows, Kind, Entity, Domain []int
	Purity                            []float64
	PA, PB                            []int
	Same                              []bool
}

// ReadGroups reads a file of groups and pairs.
func ReadGroups(path string) (*Groups, error) {
	z, err := ReadNPZ(path)
	if err != nil {
		return nil, err
	}
	for _, k := range []string{"g_start", "g_rows", "g_kind", "g_entity", "g_domain", "p_a", "p_b", "p_same"} {
		if z[k] == nil {
			return nil, fmt.Errorf("%s: no %s", path, k)
		}
	}
	g := &Groups{Start: z["g_start"].Ints(), Rows: z["g_rows"].Ints(), Kind: z["g_kind"].Ints(),
		Entity: z["g_entity"].Ints(), Domain: z["g_domain"].Ints(), PA: z["p_a"].Ints(), PB: z["p_b"].Ints()}
	if a := z["g_purity"]; a != nil {
		g.Purity = a.Floats()
	}
	for _, v := range z["p_same"].Floats() {
		g.Same = append(g.Same, v != 0)
	}
	return g, nil
}

// MultiLook says how to run an extractor over groups.
type MultiLook struct {
	// Inject adds, to every group, false alarms of the same mode drawn from the
	// whole file, about Inject for each look of the group: to teach and test the
	// reading of noise where the tracker took few. 0 adds none.
	Inject   float64
	Seed     uint64
	Features bool // write the raw features of extractors that give them
	Kinds    []int
}

// Run reads every group with the extractor and writes what score.py reads:
// see scripts/multilook/score.py for the arrays.
func (o MultiLook) Run(x multi.Extractor, lt *LookTable, g *Groups) *NPZ {
	G := len(g.Kind)
	nan := math.NaN()
	C := len(class.All)
	gn, gsides := make([]int32, G), make([]int32, G)
	span, length, lsd, width, wsd := nans(G), nans(G), nans(G), nans(G), nans(G)
	post := make([]float32, G*C)
	for i := range post {
		post[i] = float32(nan)
	}
	rowNoise := [3][]float32{}
	for k := range rowNoise {
		rowNoise[k] = make([]float32, lt.N)
		for i := range rowNoise[k] {
			rowNoise[k][i] = float32(nan)
		}
	}
	extra := map[string][]float64{}
	// Summaries are kept only for groups in pairs.
	want := map[int]bool{}
	for _, k := range o.Kinds {
		want[k] = true
	}
	// Pairs are of window groups: read them only if those are read.
	pairs := len(want) == 0 || want[2]
	inPair := make([]bool, G)
	for i := range g.PA {
		if pairs {
			inPair[g.PA[i]], inPair[g.PB[i]] = true, true
		}
	}
	sums := make([]*multi.Summary, G)
	// Noise to inject, by mode.
	var pool [3][]int
	if o.Inject > 0 {
		for i, v := range lt.Noise {
			if v && lt.Mode[i] >= 0 && lt.Mode[i] < 3 {
				pool[lt.Mode[i]] = append(pool[lt.Mode[i]], i)
			}
		}
	}
	feat, _ := x.(multi.Featured)
	type lookFeat struct {
		row, kind int
		noise     bool
		f         []float64
	}
	var feats []lookFeat
	var mu sync.Mutex
	work := make(chan int)
	var wg sync.WaitGroup
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for gi := range work {
				rows := g.Rows[g.Start[gi]:g.Start[gi+1]]
				rng := rand.New(rand.NewPCG(o.Seed, uint64(gi)))
				looks := make([]multi.Look, 0, len(rows))
				idx := make([]int, 0, len(rows))
				for _, r := range rows {
					looks = append(looks, lt.Look(r))
					idx = append(idx, r)
				}
				if o.Inject > 0 && len(rows) > 0 {
					m := lt.Mode[rows[0]]
					k := int(o.Inject*float64(len(rows)) + rng.Float64())
					for range k {
						if m < 0 || m >= 3 || len(pool[m]) == 0 {
							break
						}
						r := pool[m][rng.IntN(len(pool[m]))]
						near := rows[rng.IntN(len(rows))]
						l := lt.Look(r)
						l.Aspect = math.Mod(lt.Bearing[r]-lt.Course[near]+720, 360)
						l.AspectSigma = lt.Looks[near].AspectSigma
						l.T = lt.Looks[near].T + rng.Float64()
						looks = append(looks, l)
						idx = append(idx, r)
					}
					ord := make([]int, len(looks))
					for i := range ord {
						ord[i] = i
					}
					sort.SliceStable(ord, func(a, b int) bool { return looks[ord[a]].T < looks[ord[b]].T })
					l2, i2 := make([]multi.Look, len(ord)), make([]int, len(ord))
					for i, j := range ord {
						l2[i], i2[i] = looks[j], idx[j]
					}
					looks, idx = l2, i2
				}
				s := x.Summarize(looks)
				var lf [][]float64
				if o.Features && feat != nil {
					lf = feat.LookFeatures(looks, &s)
				}
				for i := range looks {
					looks[i].Power = nil
				}
				mu.Lock()
				gn[gi], gsides[gi] = int32(s.N), int32(s.Sides)
				span[gi], length[gi], lsd[gi], width[gi], wsd[gi] = s.Span, s.Length, s.LengthSigma, s.Width, s.WidthSigma
				if s.ClassLL != nil {
					p := Posterior(s.ClassLL, g.Domain[gi])
					for c := range C {
						post[gi*C+c] = float32(p[c])
					}
				}
				k := g.Kind[gi]
				for i, r := range idx {
					if k >= 0 && k < 3 && i < len(s.NoiseProb) {
						rowNoise[k][r] = float32(s.NoiseProb[i])
					}
					if lf != nil && i < len(lf) {
						feats = append(feats, lookFeat{r, k, lt.Noise[r], lf[i]})
					}
				}
				for name, v := range s.Extra {
					if extra[name] == nil {
						extra[name] = nans(G)
					}
					extra[name][gi] = v
				}
				if inPair[gi] {
					s.NoiseProb = nil
					sums[gi] = &s
				}
				mu.Unlock()
			}
		}()
	}
	for gi := range G {
		if len(want) == 0 || want[g.Kind[gi]] || inPair[gi] {
			work <- gi
		}
	}
	close(work)
	wg.Wait()

	z := NewNPZ()
	z.Strings("method", []string{x.Name()})
	z.I32("g_n", gn)
	z.I32("g_sides", gsides)
	z.F64("g_span", span)
	z.F64("g_length", length)
	z.F64("g_length_sigma", lsd)
	z.F64("g_width", width)
	z.F64("g_width_sigma", wsd)
	z.F32s("g_class_post", post, C)
	for k := range rowNoise {
		z.F32(fmt.Sprintf("row_noise_%d", k), rowNoise[k])
	}
	for name, v := range extra {
		z.F64("g_extra_"+name, v)
	}
	same := make([]float64, len(g.PA))
	var pf []float32
	nf := 0
	for i := range g.PA {
		a, b := sums[g.PA[i]], sums[g.PB[i]]
		same[i] = nan
		if a != nil && b != nil {
			same[i] = x.Same(a, b)
			if o.Features && feat != nil {
				f := feat.PairFeatures(a, b)
				if nf == 0 {
					nf = len(f)
					pf = make([]float32, 0, nf*len(g.PA))
				}
				for k := range nf {
					pf = append(pf, float32(f[k]))
				}
				continue
			}
		}
		if o.Features && nf > 0 {
			for range nf {
				pf = append(pf, float32(nan))
			}
		}
	}
	z.F64("pair_same", same)
	if o.Features && nf > 0 && len(pf) == nf*len(g.PA) {
		z.F32s("pair_feat", pf, nf)
	}
	if len(feats) > 0 {
		sort.Slice(feats, func(a, b int) bool {
			if feats[a].kind != feats[b].kind {
				return feats[a].kind < feats[b].kind
			}
			return feats[a].row < feats[b].row
		})
		nf := len(feats[0].f)
		row, kind := make([]int32, len(feats)), make([]int8, len(feats))
		label := make([]bool, len(feats))
		v := make([]float32, 0, nf*len(feats))
		for i, f := range feats {
			row[i], kind[i], label[i] = int32(f.row), int8(f.kind), f.noise
			for k := range nf {
				v = append(v, float32(f.f[k]))
			}
		}
		z.I32("look_row", row)
		z.I8("look_kind", kind)
		z.Bool("look_noise", label)
		z.F32s("look_feat", v, nf)
	}
	return z
}

// Posterior turns log likelihoods by class into probabilities, with the same
// prior for every class of a domain (0 ground, 1 maritime, 2 air) and none for
// the others. A domain out of range gives all classes the same prior.
func Posterior(ll []float64, domain int) []float64 {
	p := make([]float64, len(ll))
	top := math.Inf(-1)
	for c, v := range ll {
		if InDomain(c, domain) && v > top {
			top = v
		}
	}
	sum := 0.0
	for c, v := range ll {
		if InDomain(c, domain) && !math.IsInf(top, -1) {
			p[c] = math.Exp(v - top)
			sum += p[c]
		}
	}
	for c := range p {
		if sum > 0 {
			p[c] /= sum
		} else if InDomain(c, domain) {
			p[c] = 1
		}
	}
	if sum == 0 {
		n := 0.0
		for _, v := range p {
			n += v
		}
		for c := range p {
			p[c] /= max(n, 1)
		}
	}
	return p
}

// InDomain says whether class c can be found in a domain (0 ground, 1
// maritime, 2 air), by its kind or the second domain it works in.
func InDomain(c, domain int) bool {
	if domain < 0 || domain > 2 {
		return true
	}
	k := wire.Kind(domain + 1)
	return class.All[c].Kind == k || class.All[c].Also == k
}

func nans(n int) []float64 {
	o := make([]float64, n)
	for i := range o {
		o[i] = math.NaN()
	}
	return o
}

// PrepRows is what every look shows alone (multi.Prepare), by row.
func PrepRows(lt *LookTable) *NPZ {
	n := lt.N
	cols := []string{"extent_m", "extent_sigma_m", "peak_snr_db", "inside", "outside", "flat", "peak_share", "centroid_bin", "first_bin", "last_bin", "total_dbsm"}
	v := make([][]float64, len(cols))
	for k := range v {
		v[k] = nans(n)
	}
	var wg sync.WaitGroup
	w := runtime.GOMAXPROCS(0)
	for p := range w {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := p; i < n; i += w {
				l := lt.Look(i)
				t := multi.Prepare(&l)
				if !t.OK {
					continue
				}
				gain := 1.5 * 1.238 // bins for each resolution cell, times the window's noise bandwidth
				for k, x := range []float64{t.Extent, t.ExtentSigma, t.PeakSNR, float64(t.Inside), float64(t.Outside), t.Flat, t.PeakShare, t.Centroid, float64(t.First), float64(t.Last), 10 * math.Log10(max(t.Total, 1e-12)/gain)} {
					v[k][i] = x
				}
			}
		}()
	}
	wg.Wait()
	z := NewNPZ()
	for k, c := range cols {
		z.F64(c, v[k])
	}
	return z
}
