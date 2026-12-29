package tracker

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"

	"github.com/parquet-go/parquet-go"

	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Recording tracks the measurements of a recording and writes the tracks beside
// them. It takes them second by second, as they were made. Tracks that are there
// already are replaced.
func Recording(ctx context.Context, cfg Config, s *objstore.Store, prefix string) error {
	files, err := s.List(ctx, prefix+"/measurements/")
	if err != nil {
		return err
	}
	if len(files) == 0 {
		return fmt.Errorf("there are no measurements under %s", prefix)
	}
	if err := s.RemoveAll(ctx, prefix+"/tracks/"); err != nil {
		return err
	}
	tr := New(cfg)
	out := objstore.NewParquet[wire.TrackRow](ctx, s, prefix+"/tracks", 100_000, 2)
	var second []wire.Measurement
	var until int64 // the end of the second being gathered, in ms; not part of it
	read := 0
	next := func() error {
		for _, t := range tr.Process(second, until) {
			if err := out.Write(t.Row()); err != nil {
				return err
			}
		}
		second = second[:0]
		until += 1000
		return ctx.Err()
	}
	for _, f := range files {
		b, err := s.Get(ctx, f.Key)
		if err != nil {
			return err
		}
		r := parquet.NewGenericReader[wire.MeasurementRow](bytes.NewReader(b))
		rows := make([]wire.MeasurementRow, 10_000)
		for done := false; !done; {
			n, err := r.Read(rows)
			if done = errors.Is(err, io.EOF); err != nil && !done {
				return fmt.Errorf("%s: %w", f.Key, err)
			}
			for i := range rows[:n] {
				m := rows[i].Measurement()
				if until == 0 {
					until = m.T/1000*1000 + 1000
				}
				for m.T >= until {
					if err := next(); err != nil {
						return err
					}
				}
				second = append(second, m)
			}
			read += n
		}
	}
	if err := next(); err != nil {
		return err
	}
	if err := out.Close(); err != nil {
		return err
	}
	slog.Info("recording tracked", "prefix", prefix, "measurements", read, "track_reports", out.Rows())
	return nil
}
