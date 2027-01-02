package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/hotstate"
)

// rcsLooks writes every detection of an entity with its true geometry and what
// the hot path can read from it, for the study of RCS and length
// (docs/hotpath/RCS.md, docs/hotpath/rcs_pairs.py).
func rcsLooks(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording to read")
	hours := fs.Float64("hours", 0, "use only the first hours")
	harsh := fs.String("harsh", "", "make RCS harsher first: none, mild, harsh, or aspect=4,corr=3,grazing=5,sat=2,dof=4,seed=1")
	out := fs.String("o", "looks.csv.gz", "file to write, gzipped CSV")
	learned := fs.Bool("learned", false, "add what the network of internal/hrr/nn says of each look")
	fs.Parse(args)
	h, err := hotstate.Harshness(*harsh)
	if err != nil {
		return err
	}
	r, err := lab.Load(*in, time.Duration(*hours*float64(time.Hour)))
	if err != nil {
		return err
	}
	if h != nil {
		fmt.Fprintf(os.Stderr, "harsh RCS %q added %.2f dB (one sigma)\n", h.Name, r.Harshen(h))
	}
	cols := hotstate.Columns
	if *learned {
		cols = hotstate.Both
	}
	n, err := r.WriteLooks(*out, cols)
	fmt.Fprintf(os.Stderr, "%d looks of entities written to %s\n", n, *out)
	return err
}
