package fusion

import (
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"reflect"
	"slices"

	"github.com/klauspost/compress/zstd"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/snap"
)

// A snapshot is the whole state of an engine between two files: the graph with
// its nodes, pieces, hits, streams and entities, the cutter, the checks of
// trust, prints, starts, the random source and what was told. Loaded, the engine
// goes on exactly as one that never stopped. It is written by package snap,
// which takes every field, also those added later; this file says only what is
// not saved because the program has it anyway, and what must be set again.

// snapRegistry holds the types that stand in interfaces of the engine.
var snapRegistry = snap.NewRegistry(&rand.PCG{})

// funcsSetAgain are the functions in the state of an engine that a snapshot
// does not hold and that Restore sets again. A new one makes Snapshot fail
// until it is named here and set in Restore.
var funcsSetAgain = []string{
	typeOf[Config]() + ".Trace",
	typeOf[Config]() + ".Told",
	typeOf[Graph]() + ".warn",
	typeOf[Registry]() + ".Horizon",
}

func typeOf[T any]() string {
	t := reflect.TypeFor[T]()
	return t.PkgPath() + "." + t.Name()
}

// built is what the program has anyway: the learned numbers, libraries and the
// reader of many looks.
func built(l *Learned, libs Libraries, ml *multiLook) []any {
	x := []any{l}
	if l.Gate != nil {
		x = append(x, l.Gate)
	}
	for _, lib := range libs.Sets {
		x = append(x, lib)
	}
	if ml != nil {
		x = append(x, ml)
	}
	return x
}

func (e *Engine) snapOptions() snap.Options {
	return snap.Options{External: built(e.Learned, e.Libs, e.ml), Registry: snapRegistry}
}

// SnapshotStats say what a snapshot holds.
type SnapshotStats struct {
	Objects int
	Raw     int64 // bytes before compression
}

// SnapshotSizes counts, by type of object, how many a snapshot would hold and
// their bytes before compression.
func (e *Engine) SnapshotSizes() (map[string][2]int64, error) {
	o := e.snapOptions()
	o.Sizes = true
	st, err := snap.Write(io.Discard, e, o)
	return st.Sizes, err
}

// ErrSnapshotSchema says that a snapshot was made by a program whose state has
// other fields. It cannot be used; start from the beginning instead.
var ErrSnapshotSchema = snap.ErrSchema

// Snapshot writes the whole state, compressed. Call it between two files, not
// from within Told.
func (e *Engine) Snapshot(w io.Writer) (SnapshotStats, error) {
	z, err := zstd.NewWriter(w, zstd.WithEncoderLevel(zstd.SpeedFastest), zstd.WithEncoderConcurrency(2))
	if err != nil {
		return SnapshotStats{}, err
	}
	st, err := snap.Write(z, e, e.snapOptions())
	if err := errors.Join(err, z.Close()); err != nil {
		return SnapshotStats{}, err
	}
	for _, f := range st.Funcs {
		if !slices.Contains(funcsSetAgain, f) {
			return SnapshotStats{}, fmt.Errorf("snapshot: %s is a function that is set, which a snapshot cannot hold: "+
				"name it in funcsSetAgain in snapshot.go and set it again in Restore", f)
		}
	}
	return SnapshotStats{Objects: st.Objects, Raw: st.Bytes}, nil
}

// Restore reads an engine from a snapshot. l and libs must be those that the
// engine was made with; cfg gives the functions Trace and Told, and its other
// fields must be those of the snapshot.
func Restore(r io.Reader, cfg Config, l *Learned, libs Libraries) (*Engine, SnapshotStats, error) {
	z, err := zstd.NewReader(r, zstd.WithDecoderConcurrency(2))
	if err != nil {
		return nil, SnapshotStats{}, err
	}
	defer z.Close()
	ml, err := newMultiLook(cfg.MultiLook, l)
	if err != nil {
		return nil, SnapshotStats{}, err
	}
	e := new(Engine)
	st, err := snap.Read(z, e, snap.Options{External: built(l, libs, ml), Registry: snapRegistry})
	if err != nil {
		return nil, SnapshotStats{}, err
	}
	for _, f := range st.Funcs {
		if !slices.Contains(funcsSetAgain, f) {
			return nil, SnapshotStats{}, fmt.Errorf("snapshot: %s was set and cannot be set again", f)
		}
	}
	if e.Learned != l || e.Libs.ID() != libs.ID() {
		return nil, SnapshotStats{}, errors.New("snapshot: made with other learned numbers or libraries")
	}
	if a, b := comparable(e.Config), comparable(cfg); !reflect.DeepEqual(a, b) {
		return nil, SnapshotStats{}, errors.New("snapshot: made with other settings")
	}
	e.Trace, e.Told = cfg.Trace, cfg.Told
	e.IDs.Horizon = e.Graph.HorizonOf
	if e.check != nil {
		e.Graph.warn = e.check.Warnings
	}
	return e, SnapshotStats{Objects: st.Objects}, nil
}

// comparable is a config without its functions, and without what was trusted
// before the run, which the engine has taken in already.
func comparable(c Config) Config {
	c.Trace, c.Told, c.Before = nil, nil, nil
	return c
}
