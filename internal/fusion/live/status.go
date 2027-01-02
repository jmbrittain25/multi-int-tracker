package live

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// Status is how far a run is, for metrics and the scaler. Its methods may be
// called from any goroutine.
type Status struct {
	mu sync.Mutex
	s  CellStatus
}

// CellStatus is the status of one run: of the whole, or of one cell.
type CellStatus struct {
	Cell string `json:"cell,omitempty"`
	// Newest is the newest input known: found by the run, or seen in the
	// folders of the inputs. Taken is when the newest file that the engine
	// took became available. Behind is the time between, in simulated
	// seconds, and Waiting the files found but not taken yet.
	Newest      time.Time `json:"newest_input"`
	Taken       time.Time `json:"taken_until"`
	Behind      float64   `json:"behind_s"`
	Waiting     int       `json:"waiting_files"`
	Files       int       `json:"files"`
	Rounds      int       `json:"rounds"`
	Checkpoints int       `json:"checkpoints"`
	CheckpointB int       `json:"checkpoint_bytes"`
	CheckpointS float64   `json:"checkpoint_s"`
	RestoredS   float64   `json:"restored_s"` // reading the checkpoint that it began from
	Restored    bool      `json:"restored"`
	Started     time.Time `json:"started"`
	Ready       bool      `json:"ready"` // it has begun to take files
}

// Get is a copy of the status.
func (s *Status) Get() CellStatus {
	if s == nil {
		return CellStatus{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.s
	if c.Newest.After(c.Taken) && !c.Taken.IsZero() {
		c.Behind = c.Newest.Sub(c.Taken).Seconds()
	}
	return c
}

func (s *Status) update(f func(c *CellStatus)) {
	if s == nil {
		return
	}
	s.mu.Lock()
	f(&s.s)
	s.mu.Unlock()
}

// Seen notes the newest input that a look at the folders found.
func (s *Status) Seen(t time.Time) {
	s.update(func(c *CellStatus) {
		if t.After(c.Newest) {
			c.Newest = t
		}
	})
}

// backlog notes how far the runner is.
func (r *runner) status(in, tracks *source) {
	r.Status.update(func(c *CellStatus) {
		for _, s := range []*source{in, tracks} {
			if n := len(s.looks); n > 0 && s.looks[n-1].last.After(c.Newest) {
				c.Newest = s.looks[n-1].last
			}
		}
		if n := len(r.taken); n > 0 {
			c.Taken = r.taken[n-1].at
		}
		c.Waiting = len(in.waiting) + len(tracks.waiting)
		c.Files, c.Rounds = r.now.Files, r.rounds
		c.Checkpoints, c.CheckpointB, c.CheckpointS = r.cpStats.Written, r.cpStats.Bytes, r.cpStats.Took.Seconds()
		c.RestoredS, c.Restored = r.cpStats.Restored.Seconds(), r.cpStats.Restored > 0
		c.Ready = true
	})
}

// NewestInput finds the newest minute folder of some feeds under a prefix:
// three listings for each feed, however many files there are.
func NewestInput(ctx context.Context, s *objstore.Store, prefix string, feeds []string) (time.Time, error) {
	var newest time.Time
	for _, f := range feeds {
		root := strings.Trim(prefix, "/") + "/" + f + "/"
		days, err := s.Folders(ctx, root)
		if err != nil {
			return newest, err
		}
		if len(days) == 0 {
			continue
		}
		slices.Sort(days)
		minutes, err := s.Folders(ctx, days[len(days)-1])
		if err != nil || len(minutes) == 0 {
			return newest, err
		}
		slices.Sort(minutes)
		at := strings.TrimSuffix(strings.TrimPrefix(minutes[len(minutes)-1], root), "/")
		t, err := time.Parse("20060102/1504", at)
		if err != nil {
			continue
		}
		// Files of the newest minute come up to its end.
		if t = t.Add(time.Minute); t.After(newest) {
			newest = t
		}
	}
	return newest, nil
}

// Watch looks at the input folders every so often and tells the statuses.
func Watch(ctx context.Context, s *objstore.Store, every time.Duration, prefixes map[string][]string, tell func(time.Time)) {
	for ctx.Err() == nil {
		for p, feeds := range prefixes {
			if t, err := NewestInput(ctx, s, p, feeds); err == nil && !t.IsZero() {
				tell(t)
			} else if err != nil && ctx.Err() == nil {
				slog.Warn("looking for the newest input", "prefix", p, "err", err)
			}
		}
		select {
		case <-ctx.Done():
		case <-time.After(every):
		}
	}
}

// Report is what the endpoints show: the cells of this replica and the whole.
type Report struct {
	Replica string       `json:"replica"`
	Cells   []CellStatus `json:"cells"`
	// Of all cells of all replicas, as far as this replica knows: the sum and
	// the most of Behind, the files waiting, cells without an owner, replicas.
	BehindSum float64 `json:"behind_s_sum"`
	BehindMax float64 `json:"behind_s_max"`
	Waiting   int     `json:"waiting_files"`
	Unowned   int     `json:"unowned_cells"`
	Replicas  int     `json:"replicas"`
	Ready     bool    `json:"ready"`
	Alive     bool    `json:"alive"`
}

// Serve answers on addr until ctx ends: /metrics in the text format of
// Prometheus, /backlog as JSON for a scaler, /healthz while alive and /readyz
// once ready.
func Serve(ctx context.Context, addr string, report func() Report) error {
	mux := http.NewServeMux()
	mux.HandleFunc("/backlog", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(report())
	})
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		writeMetrics(w, report())
	})
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		if !report().Alive {
			http.Error(w, "stuck", http.StatusServiceUnavailable)
			return
		}
		fmt.Fprintln(w, "ok")
	})
	mux.HandleFunc("/readyz", func(w http.ResponseWriter, _ *http.Request) {
		if !report().Ready {
			http.Error(w, "not ready", http.StatusServiceUnavailable)
			return
		}
		fmt.Fprintln(w, "ok")
	})
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() {
		<-ctx.Done()
		c, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Second)
		defer cancel()
		srv.Shutdown(c)
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func writeMetrics(w http.ResponseWriter, r Report) {
	type metric struct{ name, help, kind string }
	cell := []struct {
		metric
		v func(c CellStatus) float64
	}{
		{metric{"fusion_backlog_seconds", "Simulated seconds between the newest input and the newest file taken.", "gauge"}, func(c CellStatus) float64 { return c.Behind }},
		{metric{"fusion_backlog_files", "Files found and not yet taken.", "gauge"}, func(c CellStatus) float64 { return float64(c.Waiting) }},
		{metric{"fusion_files_total", "Files taken.", "counter"}, func(c CellStatus) float64 { return float64(c.Files) }},
		{metric{"fusion_rounds_total", "Rounds of matching.", "counter"}, func(c CellStatus) float64 { return float64(c.Rounds) }},
		{metric{"fusion_checkpoints_total", "Checkpoints written.", "counter"}, func(c CellStatus) float64 { return float64(c.Checkpoints) }},
		{metric{"fusion_checkpoint_bytes", "Size of the newest checkpoint.", "gauge"}, func(c CellStatus) float64 { return float64(c.CheckpointB) }},
		{metric{"fusion_checkpoint_seconds", "Time to write the newest checkpoint.", "gauge"}, func(c CellStatus) float64 { return c.CheckpointS }},
		{metric{"fusion_restore_seconds", "Time to read the checkpoint that the run began from.", "gauge"}, func(c CellStatus) float64 { return c.RestoredS }},
	}
	for _, m := range cell {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n", m.name, m.help, m.name, m.kind)
		for _, c := range r.Cells {
			fmt.Fprintf(w, "%s{replica=%q,cell=%q} %g\n", m.name, r.Replica, c.Cell, m.v(c))
		}
	}
	whole := []struct {
		metric
		v float64
	}{
		{metric{"fusion_whole_backlog_seconds_sum", "Sum of the backlog of all cells, as this replica knows it.", "gauge"}, r.BehindSum},
		{metric{"fusion_whole_backlog_seconds_max", "Most backlog of any cell.", "gauge"}, r.BehindMax},
		{metric{"fusion_whole_backlog_files", "Files waiting in all cells.", "gauge"}, float64(r.Waiting)},
		{metric{"fusion_unowned_cells", "Cells that no replica owns.", "gauge"}, float64(r.Unowned)},
		{metric{"fusion_replicas", "Replicas alive.", "gauge"}, float64(r.Replicas)},
		{metric{"fusion_cells_owned", "Cells that this replica owns.", "gauge"}, float64(len(r.Cells))},
	}
	for _, m := range whole {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n%s{replica=%q} %g\n", m.name, m.help, m.name, m.kind, m.name, r.Replica, m.v)
	}
}
