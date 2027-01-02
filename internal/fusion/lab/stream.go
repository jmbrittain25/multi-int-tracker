package lab

import (
	"bufio"
	"encoding/gob"
	"errors"
	"io"
	"os"
	"time"

	"github.com/klauspost/compress/zstd"
)

// Stream reads a recording one item at a time and forgets each after each has
// seen it, for recordings too long to hold in memory. The Recording that each is
// given has everything but the items. part, if not zero, keeps only the first
// part, as Load does.
func Stream(path string, part time.Duration, each func(r *Recording, it *Item) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	z, err := zstd.NewReader(bufio.NewReaderSize(f, 1<<20))
	if err != nil {
		return err
	}
	defer z.Close()
	g := gob.NewDecoder(io.Reader(z))
	var h head
	r := &Recording{}
	if err := errors.Join(g.Decode(&h), g.Decode(&r.Beings)); err != nil {
		return err
	}
	r.Start, r.End, r.Lies, r.Offsets = h.Start, h.End, h.Lies, h.Offsets
	if part > 0 && h.Start.Add(part).Before(h.End) {
		r.End = h.Start.Add(part)
	}
	for range h.Items {
		var it Item
		if err := g.Decode(&it); err != nil {
			return err
		}
		if !it.Header().Available.Before(r.End) && r.End.Before(h.End) {
			break
		}
		if err := each(r, &it); err != nil {
			return err
		}
	}
	return nil
}
