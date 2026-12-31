package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"runtime"
	"syscall"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// tracer writes, for each hour of data, how large the working set is, how
// long the rounds took and how much memory is held.
type tracer struct {
	e       *fusion.Engine
	f       *os.File
	w       *bufio.Writer
	start   float64
	next    float64
	rounds  int
	wall    time.Time
	cpu     float64
	started time.Time
}

// Hour is one line of a trace.
type Hour struct {
	Hour     float64                  `json:"hour"`     // of data, since the first round
	Rounds   int                      `json:"rounds"`   // in this hour
	Wall     float64                  `json:"wall_s"`   // real seconds for this hour of data
	CPU      float64                  `json:"cpu_s"`    // processor seconds for it
	Heap     float64                  `json:"heap_mb"`  // live heap after a collection
	Nodes    int                      `json:"nodes"`    // in the working set
	Entities int                      `json:"entities"` // in it
	Streams  int                      `json:"streams"`  // addresses in it
	Asleep   int                      `json:"asleep"`   // dormant addresses kept as summaries
	Slept    int                      `json:"slept"`    // entities that left the working set so far
	Woken    int                      `json:"woken"`    // addresses that came back
	Levels   map[string]int           `json:"levels"`   // entities by the level of their settings
	Learned  map[string]fusion.Learnt `json:"learned,omitempty"`
}

func newTracer(path string) (*tracer, error) {
	t := &tracer{wall: time.Now(), started: time.Now()}
	if path == "" {
		return t, nil
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	t.f, t.w = f, bufio.NewWriter(f)
	t.cpu = cpuSeconds()
	return t, nil
}

func cpuSeconds() float64 {
	var r syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &r) != nil {
		return 0
	}
	return float64(r.Utime.Nano()+r.Stime.Nano()) / 1e9
}

// round is called at the end of every round.
func (t *tracer) round() {
	if t.w == nil || t.e == nil {
		return
	}
	g := t.e.Graph
	t.rounds++
	if t.start == 0 {
		t.start, t.next = g.Now, g.Now+3600
	}
	if g.Now < t.next {
		return
	}
	t.next += 3600
	var m runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&m)
	c := cpuSeconds()
	h := Hour{Hour: (g.Now - t.start) / 3600, Rounds: t.rounds, Wall: time.Since(t.wall).Seconds(), CPU: c - t.cpu, Heap: float64(m.HeapAlloc) / 1e6}
	h.Nodes, h.Entities, h.Streams = g.Kept()
	h.Asleep = len(g.Asleep())
	h.Slept, h.Woken = t.e.Slept()
	h.Levels = g.Levels()
	if tu := t.e.Tuner(); tu != nil {
		h.Learned = tu.State.Learned
	}
	t.rounds, t.wall, t.cpu = 0, time.Now(), cpuSeconds()
	b, _ := json.Marshal(h)
	t.w.Write(append(b, '\n'))
	t.w.Flush()
}

func (t *tracer) close() error {
	if t.f == nil {
		return nil
	}
	return errors.Join(t.w.Flush(), t.f.Close())
}

// readTuned reads settings learned before. A file that is not there is
// nothing to start from.
func readTuned(path string) (*fusion.SettingsState, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	s := &fusion.SettingsState{}
	return s, json.Unmarshal(b, s)
}
