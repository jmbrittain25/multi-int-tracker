package fusion

import (
	"bytes"
	_ "embed"
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"sync"

	"github.com/klauspost/compress/zstd"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
)

// Libraries is the library of what classes look like to radar: one Library for
// each bandwidth that the radars use, as a finer profile looks different, and
// what the library says of itself. The fusion owns it. A tracker that compares
// features loads the same file and asks through feedtracker.Features; it holds
// no knowledge of its own.
type Libraries struct {
	Info LibraryInfo
	Sets []*Library // by bandwidth
}

// For picks the one made for the nearest bandwidth.
func (l Libraries) For(bandwidth float64) *Library {
	best := l.Sets[0]
	for _, x := range l.Sets {
		if math.Abs(math.Log(x.Bandwidth/bandwidth)) < math.Abs(math.Log(best.Bandwidth/bandwidth)) {
			best = x
		}
	}
	return best
}

// ID is the version of the library: the same numbers have the same ID.
func (l Libraries) ID() string { return l.Info.ID }

// decodeLegacy reads the libraries of the first version, which were gob in zstd.
func decodeLegacy(b []byte) ([]*Library, error) {
	z, err := zstd.NewReader(nil)
	if err != nil {
		return nil, err
	}
	defer z.Close()
	if b, err = z.DecodeAll(b, nil); err != nil {
		return nil, err
	}
	var l []*Library
	return l, gob.NewDecoder(bytes.NewReader(b)).Decode(&l)
}

// BuildLibraries learns from a catalogue of labelled looks, a stream of
// feed.LabelledLook: one library for each bandwidth in it. No look may be at an
// entity that is to be recognised later.
func BuildLibraries(r io.Reader) (Libraries, error) {
	number := map[string]int{}
	for i, c := range Classes[:len(Classes)-1] {
		number[c.ID] = i
	}
	var o []*Library
	var sums [][][elBins][azBins]pageSum
	at := map[float64]int{}
	looks := 0.0
	for d := gob.NewDecoder(r); ; {
		var l feed.LabelledLook
		if err := d.Decode(&l); err == io.EOF {
			break
		} else if err != nil {
			return Libraries{}, fmt.Errorf("reading looks: %w", err)
		}
		c, ok := number[l.Class]
		if !ok || l.Side < 0 || l.Side >= azBins || l.Elevation < 0 || l.Elevation >= elBins || !(l.Spread > 0) || !(l.Bandwidth > 0) {
			return Libraries{}, fmt.Errorf("a look at class %q, side %d, elevation %d does not fit this library", l.Class, l.Side, l.Elevation)
		}
		b, ok := at[l.Bandwidth]
		if !ok {
			b = len(o)
			at[l.Bandwidth] = b
			o = append(o, &Library{Bandwidth: l.Bandwidth, Pages: make([][elBins][azBins]Page, len(number))})
			sums = append(sums, make([][elBins][azBins]pageSum, len(number)))
		}
		k := &Classes[c]
		sums[b][c][l.Elevation][l.Side].add(l.Sigma, l.Bin, 1/l.Spread, Projected(k.Length, k.Width, k.Height, l.Az, l.El), 1)
		looks++
	}
	if len(o) == 0 {
		return Libraries{}, fmt.Errorf("there are no looks to learn from")
	}
	for b := range o {
		for c := range sums[b] {
			for e := range elBins {
				for a := range azBins {
					o[b].Pages[c][e][a] = sums[b][c][e][a].page()
				}
			}
		}
	}
	return NewLibraries(o, LibraryInfo{Origin: OriginCatalogue, Worth: catalogueWorth,
		Note: fmt.Sprintf("from a catalogue of %.0f labelled looks", looks)}), nil
}

// The libraries that come with the program.
var (
	//go:embed libraries/simulator.lib
	simulatorFile []byte
	//go:embed libraries/taught.lib
	taughtFile []byte
)

func mustRead(b []byte) Libraries {
	l, err := ReadLibraries(b)
	if err != nil {
		panic(err)
	}
	return l
}

// Simulator is the library that `sim looks | fusion library` made from the
// reflection model that the simulator itself uses. On simulated data it is
// better than any real library can be: keep it to compare with.
var Simulator = sync.OnceValue(func() Libraries { return mustRead(simulatorFile) })

// Taught is the library that started from Generic and was taught by the
// entities of one simulated day that reported what they are, as the running
// fusion would be. It owes nothing to the simulator's model of reflections.
var Taught = sync.OnceValue(func() Libraries { return mustRead(taughtFile) })

// Generic is the library from physics alone, before it has seen anything.
var Generic = sync.OnceValue(func() Libraries { return GenericLibraries(Bandwidths) })

// DefaultLibraries is the library that the programs use unless they are given
// another: Taught. On the test run it keeps identities as well as Simulator
// does, and its classes are as right as a first real library's could be.
func DefaultLibraries() Libraries { return Taught() }

// Physics is DefaultLibraries, by its old name.
func Physics() Libraries { return DefaultLibraries() }

// Named finds a library that comes with the program by its name: default,
// taught, simulator or generic.
func Named(name string) (Libraries, bool) {
	switch name {
	case "default":
		return DefaultLibraries(), true
	case OriginTaught:
		return Taught(), true
	case "simulator":
		return Simulator(), true
	case OriginGeneric:
		return Generic(), true
	}
	return Libraries{}, false
}
