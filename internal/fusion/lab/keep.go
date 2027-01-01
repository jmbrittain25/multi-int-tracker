package lab

import (
	"bufio"
	"encoding/json"
	"os"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// Keeper writes every version of every entity that a replay makes, as the
// service writes them to entities/, one JSON record a line.
type Keeper struct {
	f   *os.File
	w   *bufio.Writer
	err error
}

func Keep(path string) (*Keeper, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &Keeper{f: f, w: bufio.NewWriterSize(f, 1<<20)}, nil
}

// Round writes what the last round published.
func (k *Keeper) Round(e *fusion.Engine) {
	g := e.Graph
	at := time.UnixMilli(int64(g.Now * 1000)).UTC()
	news := e.IDs.News()
	for i := range news {
		v := &news[i]
		var rec *fusion.Record
		if v.Entity == nil {
			rec = v.Bare(at)
		} else {
			rec = g.Record(v.Entity, v.Entity.Trail(), v, nil)
		}
		b, err := json.Marshal(rec)
		if err == nil {
			_, err = k.w.Write(append(b, '\n'))
		}
		if err != nil && k.err == nil {
			k.err = err
		}
	}
}

func (k *Keeper) Close() error {
	if err := k.w.Flush(); err != nil && k.err == nil {
		k.err = err
	}
	if err := k.f.Close(); err != nil && k.err == nil {
		k.err = err
	}
	return k.err
}
