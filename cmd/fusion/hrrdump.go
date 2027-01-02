package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
)

// hrrDump writes the profiles of a recording's MTI detections, and what the
// hrr package makes of them, as NumPy files for training models in Python.
func hrrDump(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "recording.gob.zst", "recording")
	hours := fs.Float64("hours", 0, "use only the first hours; 0 for all")
	out := fs.String("o", "hrr", "folder to write into")
	fs.Parse(args)
	o, err := lab.DumpHRR(*in, time.Duration(*hours*float64(time.Hour)), *out)
	if err != nil {
		return err
	}
	fmt.Printf("%d detections with a profile, %d of them noise, by mode %v, noise by kind %v, in %s\n", o.N, o.Noise, o.Modes, o.Kinds, *out)
	return nil
}
