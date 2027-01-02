package lab

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"syscall"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/feedtracker"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// What the ways of the trade study cost, measured alone on one thread, so that
// other work on the machine counts little: the CPU time of one comparison of a
// detection with a track and of taking it in, and the time that a call to a
// scoring service takes over the network.

// PairCost is the CPU time for one pair of track and detection, in microseconds.
type PairCost struct {
	Way     string
	Compare float64
	Take    float64
	N       int
}

// threadCPU is the CPU time of the calling thread.
func threadCPU() time.Duration {
	var u syscall.Rusage
	if err := syscall.Getrusage(1, &u); err != nil { // RUSAGE_THREAD
		return 0
	}
	return time.Duration(u.Utime.Nano() + u.Stime.Nano())
}

// Detections gives those of a recording that have a profile, at most n.
func (r *Recording) Detections(n int) []*feed.Detection {
	var o []*feed.Detection
	for i := range r.Items {
		if d := r.Items[i].Detection; d != nil && len(d.HRR.Profile) > 0 {
			o = append(o, d)
			if len(o) == n {
				break
			}
		}
	}
	return o
}

// PairCosts measures each way on the detections given.
func PairCosts(dets []*feed.Detection, l *fusion.Learned, libs fusion.Libraries) []PairCost {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	r := rand.New(rand.NewPCG(3, 4))
	course := func() float64 { return r.Float64() * 2 * math.Pi }
	var out []PairCost
	states := func(way string, f feedtracker.Features) {
		// Tracks that have seen a few looks, as most have.
		ss := make([]feedtracker.FeatureState, 64)
		for i := range ss {
			ss[i] = f.New()
			for range 6 {
				ss[i].Take(dets[r.IntN(len(dets))], course(), 0.1)
			}
		}
		var cmp, take time.Duration
		for i, d := range dets {
			s, c := ss[i%len(ss)], course()
			t0 := threadCPU()
			s.Compare(d, c, 0.1)
			t1 := threadCPU()
			s.Take(d, c, 0.1)
			t2 := threadCPU()
			cmp, take = cmp+t1-t0, take+t2-t1
		}
		out = append(out, PairCost{way, us(cmp, len(dets)), us(take, len(dets)), len(dets)})
	}
	states(HotState, fusion.NewTrackFeatures(l, libs))
	states(HotAttributes, fusion.NewAttributes())
	hs := fusion.NewHintScorer(l, libs)
	hs.Take(someHints(64))
	var cmp time.Duration
	for i, d := range dets {
		t0 := threadCPU()
		hs.Score("t"+strconv.Itoa(i%64), d, course(), 0.1)
		cmp += threadCPU() - t0
	}
	out = append(out, PairCost{HotHints, us(cmp, len(dets)), 0, len(dets)})
	return out
}

func us(d time.Duration, n int) float64 { return float64(d.Microseconds()) / float64(max(1, n)) }

// someHints are hints of many kinds, for measuring.
func someHints(n int) map[string]fusion.Hint {
	o := map[string]fusion.Hint{}
	for i := range n {
		c := fusion.Classes[i%(len(fusion.Classes)-1)]
		o["t"+strconv.Itoa(i)] = fusion.Hint{Classes: []feed.Guess{{Name: c.ID, Prob: 0.8}, {Name: fusion.Classes[(i+1)%(len(fusion.Classes)-1)].ID, Prob: 0.2}}, Length: c.Length, Sigma: 0.1 * c.Length}
	}
	return o
}

// Latency is what a scoring service took for each call, in milliseconds, at a
// rate of calls.
type Latency struct {
	Rate     float64 // calls a second that were asked for
	Scoring  bool    // whether the service scored, or only answered
	Calls    int
	P50, P99 float64
	Max      float64
	Bytes    int // of a request, on average
	Late     int // calls that were not even sent in time, for lack of connections
}

// The request for one detection: its geometry and profile, and the candidate
// tracks with their course and its sigma.
func encodeRequest(d *feed.Detection, tracks []string) []byte {
	var b []byte
	f := func(v float64) { b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(v))) }
	for _, v := range []float64{d.RCS, d.RCSSigma, d.Grazing, d.LookBearing, d.HRR.Bandwidth, d.HRR.BinSpacing, d.HRR.Noise, d.HRR.Resolution,
		d.Position.Lon, d.Position.Lat, float64(d.Collected.UnixMilli() % 1e7)} {
		f(v)
	}
	b = append(b, []byte(fmt.Sprintf("%-24s", d.ID))[:24]...)
	b = binary.LittleEndian.AppendUint16(b, uint16(len(d.HRR.Profile)))
	for _, v := range d.HRR.Profile {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	b = binary.LittleEndian.AppendUint16(b, uint16(len(tracks)))
	for _, t := range tracks {
		b = append(b, []byte(fmt.Sprintf("%-8s", t))[:8]...)
		f(1.0) // course
		f(0.1) // its sigma
	}
	return b
}

func decodeRequest(b []byte) (*feed.Detection, []string, []float64, error) {
	if len(b) < 44+24+2 {
		return nil, nil, nil, fmt.Errorf("a request of %d bytes", len(b))
	}
	f := func(i int) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))) }
	d := &feed.Detection{RCS: f(0), RCSSigma: f(1), Grazing: f(2), LookBearing: f(3)}
	d.HRR.Bandwidth, d.HRR.BinSpacing, d.HRR.Noise, d.HRR.Resolution = f(4), f(5), f(6), f(7)
	b = b[44+24:]
	n := int(binary.LittleEndian.Uint16(b))
	b = b[2:]
	if len(b) < 4*n+2 {
		return nil, nil, nil, fmt.Errorf("a request cut short")
	}
	d.HRR.Profile = make([]float32, n)
	for i := range n {
		d.HRR.Profile[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	b = b[4*n:]
	k := int(binary.LittleEndian.Uint16(b))
	b = b[2:]
	if len(b) != 16*k {
		return nil, nil, nil, fmt.Errorf("a request with %d candidates in %d bytes", k, len(b))
	}
	tracks, courses := make([]string, k), make([]float64, k)
	for i := range k {
		tracks[i] = string(bytes.TrimSpace(b[16*i : 16*i+8]))
		courses[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[16*i+8:])))
	}
	return d, tracks, courses, nil
}

// ServiceLatency starts a scoring service on this machine, calls it at a rate
// for a while with detections and candidates, and measures how long each call
// takes, from the time it was due to its answer. The service scores as the
// fusion would, against hints of tracks, unless scoring is false: then it only
// answers, which is the cost of the network alone. pairs is the mean number of
// candidate tracks for one detection.
func ServiceLatency(ctx context.Context, dets []*feed.Detection, l *fusion.Learned, libs fusion.Libraries, rate, pairs float64, scoring bool, conns int, d time.Duration) (Latency, error) {
	hs := fusion.NewHintScorer(l, libs)
	hs.Take(someHints(64))
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return Latency{}, err
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		b, err := io.ReadAll(q.Body)
		if err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		det, tracks, courses, err := decodeRequest(b)
		if err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		o := make([]byte, 0, 4*len(tracks))
		for i, t := range tracks {
			s := 0.0
			if scoring {
				s = hs.Score(t, det, courses[i], 0.1)
			}
			o = binary.LittleEndian.AppendUint32(o, math.Float32bits(float32(s)))
		}
		w.Write(o)
	})}
	go srv.Serve(ln)
	defer srv.Close()
	url := "http://" + ln.Addr().String() + "/score"
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: conns, MaxConnsPerHost: conns, DisableCompression: true}}
	r := rand.New(rand.NewPCG(5, 6))
	type job struct {
		due  time.Time
		body []byte
	}
	jobs := make(chan job, conns)
	var mu sync.Mutex
	var took []float64
	var sent int
	var wg sync.WaitGroup
	for range conns {
		wg.Go(func() {
			for j := range jobs {
				resp, err := client.Post(url, "application/octet-stream", bytes.NewReader(j.body))
				if err == nil {
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
				}
				mu.Lock()
				if err == nil && resp.StatusCode == 200 {
					took = append(took, float64(time.Since(j.due).Microseconds())/1000)
				}
				mu.Unlock()
			}
		})
	}
	out := Latency{Rate: rate, Scoring: scoring}
	start := time.Now()
	next := start
	var bytesSent int
	for i := 0; time.Since(start) < d && ctx.Err() == nil; i++ {
		next = next.Add(time.Duration(r.ExpFloat64() / rate * float64(time.Second)))
		time.Sleep(time.Until(next))
		k := 1
		if f := pairs - 1; f > 0 {
			k += int(f) // a few candidates, as many as the tracker has on average
			if r.Float64() < f-math.Floor(f) {
				k++
			}
		}
		tracks := make([]string, k)
		for j := range tracks {
			tracks[j] = "t" + strconv.Itoa(r.IntN(64))
		}
		body := encodeRequest(dets[i%len(dets)], tracks)
		bytesSent += len(body)
		sent++
		select {
		case jobs <- job{next, body}:
		default:
			out.Late++
			jobs <- job{next, body}
		}
	}
	close(jobs)
	wg.Wait()
	slices.Sort(took)
	out.Calls = len(took)
	if n := len(took); n > 0 {
		out.P50, out.P99, out.Max = took[n/2], took[min(n-1, int(0.99*float64(n)))], took[n-1]
	}
	out.Bytes = bytesSent / max(1, sent)
	return out, nil
}
