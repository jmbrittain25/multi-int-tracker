package live

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"slices"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Checkpoints is the folder under the output prefix that holds snapshots of the
// whole fusion, so that a restart goes on from the newest instead of reading
// every file again. They are scratch, not results: older ones are removed.
const Checkpoints = "checkpoints"

// recent is how far back, before the newest file taken, a checkpoint lists the
// files that were taken. A file that turns up later than this behind the newest
// one is not taken after a restart from it; one that never stopped would take it.
const recent = 3 * time.Minute

// checkpointHead is what a checkpoint holds besides the engine: where the
// inputs were, and what the runner had not written yet.
type checkpointHead struct {
	Version int    `json:"version"`
	Input   string `json:"input"`
	Tracks  string `json:"tracks"`
	Model   string `json:"model"`
	// Every file that is available before From was taken, and of those after,
	// the ones in Taken.
	From     time.Time        `json:"from"`
	Taken    []takenKey       `json:"taken"`
	Progress Progress         `json:"progress"`
	Flags    []fusion.Verdict `json:"flags"`
	Minute   time.Time        `json:"minute"`
	Learned  bool             `json:"learned"`
	Rounds   int              `json:"rounds"`
	Cells    *cellIDs         `json:"cells,omitempty"`
}

// taken is a file that the engine has, by key and time.
type taken struct {
	key string
	at  time.Time
}

type takenKey struct {
	Key string `json:"k"`
	At  int64  `json:"t"` // Unix milliseconds
}

// CheckpointStats say how long checkpoints take, for the metrics.
type CheckpointStats struct {
	Written  int
	Bytes    int
	Objects  int
	Took     time.Duration // to write the newest, all in all
	Restored time.Duration // to read the one that the run began from, if any
}

// track notes a file that the engine has taken, and writes a checkpoint when
// enough rounds have passed since the last one.
func (r *runner) track(ctx context.Context, f feed.File) error {
	if r.CheckpointEvery <= 0 {
		return nil
	}
	r.taken = append(r.taken, taken{f.Key, f.Available})
	if len(r.taken) > 1<<16 && r.taken[0].at.Before(f.Available.Add(-2*recent)) {
		r.taken = slices.DeleteFunc(r.taken, func(t taken) bool { return t.at.Before(f.Available.Add(-recent - time.Minute)) })
	}
	if r.CheckpointEvery <= 0 || r.rounds-r.checkpointed < r.CheckpointEvery {
		return nil
	}
	return r.checkpoint(ctx, f.Available)
}

// checkpoint writes the state, once all that was written before it is stored.
func (r *runner) checkpoint(ctx context.Context, newest time.Time) error {
	began := time.Now()
	if err := errors.Join(r.pub.Flush(), r.memory.Wait()); err != nil {
		return err
	}
	if r.Held != nil && !r.Held() {
		return ErrLost
	}
	from := newest.Add(-recent).Truncate(time.Minute)
	keep := slices.IndexFunc(r.taken, func(t taken) bool { return !t.at.Before(from) })
	if keep < 0 {
		keep = len(r.taken)
	}
	r.taken = slices.Delete(r.taken, 0, keep)
	h := checkpointHead{Version: version, Input: r.In, Tracks: r.Tracks, Model: r.model, From: from,
		Progress: r.now, Flags: r.flags, Minute: r.minute, Learned: r.learned, Rounds: r.rounds, Cells: r.cells}
	for _, t := range r.taken {
		h.Taken = append(h.Taken, takenKey{t.key, t.at.UnixMilli()})
	}
	head, err := json.Marshal(h)
	if err != nil {
		return err
	}
	var buf bytes.Buffer
	buf.Grow(r.cpStats.Bytes + 1<<20)
	buf.Write(binary.AppendUvarint(nil, uint64(len(head))))
	buf.Write(head)
	st, err := r.engine.Snapshot(&buf)
	if err != nil {
		return err
	}
	key := fmt.Sprintf("%s/%s/%s-%06d.snap", r.home(), Checkpoints, newest.UTC().Format("20060102T150405.000Z"), r.rounds)
	if err := r.store.Put(ctx, key, buf.Bytes()); err != nil {
		slog.Warn("writing a checkpoint", "key", key, "err", err)
		return nil // the next one may work; a restart goes back further
	}
	r.checkpointed = r.rounds
	r.cpStats.Written++
	r.cpStats.Bytes, r.cpStats.Objects, r.cpStats.Took = buf.Len(), st.Objects, time.Since(began)
	slog.Info("checkpoint", "key", key, "MB", buf.Len()>>20, "objects", st.Objects, "took", time.Since(began).Round(time.Millisecond))
	r.prune(ctx)
	return nil
}

// prune removes all but the newest checkpoints.
func (r *runner) prune(ctx context.Context) {
	keys, err := r.checkpoints(ctx)
	if err != nil || len(keys) <= max(1, r.CheckpointKeep) {
		return
	}
	for _, k := range keys[max(1, r.CheckpointKeep):] {
		if err := r.store.Remove(ctx, k); err != nil {
			slog.Warn("removing an old checkpoint", "key", k, "err", err)
		}
	}
}

// checkpoints lists the keys of the checkpoints, newest first.
func (r *runner) checkpoints(ctx context.Context) ([]string, error) {
	list, err := r.store.List(ctx, r.home()+"/"+Checkpoints+"/")
	if err != nil {
		return nil, err
	}
	var keys []string
	for _, o := range list {
		if strings.HasSuffix(o.Key, ".snap") {
			keys = append(keys, o.Key)
		}
	}
	slices.Sort(keys)
	slices.Reverse(keys)
	return keys, nil
}

// restore takes up the newest checkpoint that can be read and belongs to these
// results. Without one, the run starts from the first file.
func (r *runner) restore(ctx context.Context, cfg fusion.Config) (bool, error) {
	if r.CheckpointEvery <= 0 {
		return false, nil
	}
	keys, err := r.checkpoints(ctx)
	if err != nil {
		return false, err
	}
	for _, key := range keys {
		began := time.Now()
		b, err := r.store.Get(ctx, key)
		if err != nil {
			if ctx.Err() != nil {
				return false, ctx.Err()
			}
			slog.Warn("reading a checkpoint", "key", key, "err", err)
			continue
		}
		h, e, err := r.readCheckpoint(b, cfg)
		if err != nil {
			slog.Warn("passing over a checkpoint", "key", key, "err", err)
			continue
		}
		r.engine = e
		r.now, r.flags, r.minute, r.learned = h.Progress, h.Flags, h.Minute, h.Learned
		r.rounds, r.checkpointed, r.cells = h.Rounds, h.Rounds, h.Cells
		if r.Cell != nil && (r.cells == nil || r.cells.Name != r.Cell.Name()) {
			slog.Warn("passing over a checkpoint of another cell", "key", key)
			continue
		}
		r.from = h.From
		r.skip = map[string]bool{}
		for _, k := range h.Taken {
			r.skip[k.Key] = true
			r.taken = append(r.taken, taken{k.Key, time.UnixMilli(k.At)})
		}
		r.cpStats.Restored = time.Since(began)
		if onRestore != nil {
			onRestore(key)
		}
		slog.Info("going on from a checkpoint", "key", key, "MB", len(b)>>20, "simulated", h.Progress.Until.Format(time.RFC3339),
			"files", h.Progress.Files, "took", r.cpStats.Restored.Round(time.Millisecond))
		return true, nil
	}
	return false, nil
}

func (r *runner) readCheckpoint(b []byte, cfg fusion.Config) (*checkpointHead, *fusion.Engine, error) {
	rd := bytes.NewReader(b)
	n, err := binary.ReadUvarint(rd)
	if err != nil || n > uint64(rd.Len()) {
		return nil, nil, errors.New("no head")
	}
	head := make([]byte, n)
	io.ReadFull(rd, head)
	h := new(checkpointHead)
	if err := json.Unmarshal(head, h); err != nil {
		return nil, nil, err
	}
	if h.Version != version || h.Input != r.In || h.Tracks != r.Tracks || h.Model != r.model {
		return nil, nil, errors.New("made by another version, or for other input or settings")
	}
	e, _, err := fusion.Restore(rd, cfg, r.Model, r.Libs)
	if err != nil {
		return nil, nil, err
	}
	return h, e, nil
}

// taking says whether a file is still to be given to the engine after a
// restart from a checkpoint.
func (r *runner) taking(f feed.File) bool {
	if r.skip == nil {
		return true
	}
	return !f.Available.Before(r.from) && !r.skip[f.Key]
}

// onRestore, if set, hears from which checkpoint a run goes on. For tests.
var onRestore func(key string)

// onFile, if set, hears how many files a run has taken, after each one. For
// tests that stop a run at a given file, whatever the load of the machine.
var onFile func(files int)
