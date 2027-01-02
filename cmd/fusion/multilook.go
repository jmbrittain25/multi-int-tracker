package main

import (
	"flag"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion/lab"
	"github.com/jmbrittain25/multi-int-tracker/internal/hrr/multi"
)

// multilook runs an extractor of many looks over the groups of a looks file and
// writes what it says of each group, look and pair, for scripts/multilook/score.py.
func multilook(fs *flag.FlagSet, args []string) error {
	in := fs.String("looks", "looks.npz", "looks file of `fusion looks`")
	groups := fs.String("groups", "groups.npz", "groups file of scripts/multilook/groups.py")
	name := fs.String("x", "classic", "extractor: "+strings.Join(multi.Names(), ", "))
	out := fs.String("o", "multilook.npz", "file to write")
	inject := fs.Float64("inject", 0, "false alarms to add to each group, for each of its looks")
	seed := fs.Uint64("seed", 1, "seed of what is added")
	features := fs.Bool("features", false, "also write the raw features behind noise and same")
	kinds := fs.String("kinds", "", "group kinds to read, as 0,1,2; empty: all")
	rows := fs.String("rows", "", "also write what one look shows alone, for every row, to this file")
	fs.Parse(args)
	x, ok := multi.Lookup(*name)
	if !ok {
		return fmt.Errorf("no extractor %q: have %s", *name, strings.Join(multi.Names(), ", "))
	}
	began := time.Now()
	lt, err := lab.ReadLooks(*in)
	if err != nil {
		return err
	}
	g, err := lab.ReadGroups(*groups)
	if err != nil {
		return err
	}
	fmt.Printf("read %d looks, %d groups, %d pairs in %.0f s\n", lt.N, len(g.Kind), len(g.PA), time.Since(began).Seconds())
	if *rows != "" {
		if err := lab.PrepRows(lt).Save(*rows); err != nil {
			return err
		}
	}
	o := lab.MultiLook{Inject: *inject, Seed: *seed, Features: *features}
	for _, k := range strings.Split(*kinds, ",") {
		if v, err := strconv.Atoi(strings.TrimSpace(k)); err == nil {
			o.Kinds = append(o.Kinds, v)
		}
	}
	began = time.Now()
	z := o.Run(x, lt, g)
	fmt.Printf("%s: %d groups on %d cores in %.0f s\n", x.Name(), len(g.Kind), runtime.GOMAXPROCS(0), time.Since(began).Seconds())
	return z.Save(*out)
}
