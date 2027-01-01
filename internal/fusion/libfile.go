package fusion

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"
	"time"
)

// A library file is what a process on the hot path loads: plain enough to read
// in a few lines of C++, and the same file wherever it is used. It is
//
//	fusion-library 1\n
//	a header of JSON, LibraryInfo, on one line\n
//	the pages, as little-endian float32
//
// The pages come by bandwidth (in the order of the header), class (of its
// list), elevation (0 to elevations-1) and side (0 to sides-1). Each page is
// mean (dBsm), sd (dB), looks, taught, and bins numbers for the shape: the share
// of the reflection at each place along the line of sight, from -spread/2 to
// +spread/2 times the size of the class on that line, around the middle of the
// reflection. Each page holds 4+bins numbers.

// LibraryFormat is the version of the file format.
const LibraryFormat = 1

const libraryMagic = "fusion-library 1\n"

// Origins of a library.
const (
	OriginGeneric   = "generic"   // physics only, before any data
	OriginCatalogue = "catalogue" // from labelled looks of a catalogue of signatures
	OriginTaught    = "taught"    // a parent, taught by entities that said what they are
	OriginWrong     = "wrong"     // spoilt on purpose, to test with
	OriginLegacy    = "legacy"    // read from a file of the first version
)

// LibraryInfo is what a library says of itself. ID depends on the numbers only,
// so that two processes with the same ID score alike.
type LibraryInfo struct {
	Format int    `json:"format"`
	ID     string `json:"id"`
	Parent string `json:"parent,omitempty"` // the ID of the library it was taught from
	Origin string `json:"origin"`
	// Made is when it was written; it is no part of the ID.
	Made time.Time `json:"made"`
	// Looks are the labelled looks that taught it, over all its ancestors.
	Looks float64 `json:"looks"`
	// Worth is how many looks a page that was not taught counts for when the
	// library is taught further. Physics is worth little, a catalogue more.
	Worth      float64   `json:"worth"`
	Classes    []string  `json:"classes"`
	Sides      int       `json:"sides"`
	Elevations int       `json:"elevations"`
	Bins       int       `json:"bins"`
	Spread     float64   `json:"spread"`
	Bandwidths []float64 `json:"bandwidths_hz"`
	Note       string    `json:"note,omitempty"`
}

// catalogueWorth is what a page from a catalogue counts for when it is taught:
// what the library that came from the simulator's model always had.
const catalogueWorth = 12

// NewLibraries puts libraries and what is known of them together, and gives
// them their ID.
func NewLibraries(sets []*Library, info LibraryInfo) Libraries {
	for _, s := range sets {
		for c := range s.Pages {
			for e := range elBins {
				for a := range azBins {
					p := &s.Pages[c][e][a]
					// As the file holds them, so that a library read is the one written.
					p.Mean, p.SD, p.N, p.Taught = f32(p.Mean), f32(p.SD), f32(p.N), f32(p.Taught)
				}
			}
		}
	}
	l := Libraries{Info: info, Sets: sets}
	l.Info.Format = LibraryFormat
	l.Info.Classes = l.Info.Classes[:0]
	for _, c := range Classes[:len(Classes)-1] {
		l.Info.Classes = append(l.Info.Classes, c.ID)
	}
	l.Info.Sides, l.Info.Elevations, l.Info.Bins, l.Info.Spread = azBins, elBins, posBins, spread
	l.Info.Bandwidths = nil
	for _, s := range sets {
		l.Info.Bandwidths = append(l.Info.Bandwidths, s.Bandwidth)
	}
	var body bytes.Buffer
	l.writeBody(&body)
	l.Info.ID = libraryID(&l.Info, body.Bytes())
	return l
}

// libraryID is a sum of the layout and the numbers.
func libraryID(info *LibraryInfo, body []byte) string {
	h := sha256.New()
	fmt.Fprintf(h, "%d %v %d %d %d %g %v\n", LibraryFormat, info.Classes, info.Sides, info.Elevations, info.Bins, info.Spread, info.Bandwidths)
	h.Write(body)
	return hex.EncodeToString(h.Sum(nil))[:12]
}

func (l Libraries) writeBody(w io.Writer) {
	row := make([]float32, 4+posBins)
	buf := make([]byte, 4*len(row))
	for _, s := range l.Sets {
		for c := range s.Pages {
			for e := range elBins {
				for a := range azBins {
					p := &s.Pages[c][e][a]
					row[0], row[1], row[2], row[3] = float32(p.Mean), float32(p.SD), float32(p.N), float32(p.Taught)
					copy(row[4:], p.Shape[:])
					for i, v := range row {
						binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
					}
					w.Write(buf)
				}
			}
		}
	}
}

// Encode writes the library file.
func (l Libraries) Encode() ([]byte, error) {
	var body bytes.Buffer
	l.writeBody(&body)
	info := l.Info
	if info.Made.IsZero() {
		info.Made = time.Now().UTC().Truncate(time.Second)
	}
	if id := libraryID(&info, body.Bytes()); id != info.ID {
		return nil, fmt.Errorf("library %s holds other numbers than its ID says (%s)", info.ID, id)
	}
	head, err := json.Marshal(info)
	if err != nil {
		return nil, err
	}
	var o bytes.Buffer
	o.WriteString(libraryMagic)
	o.Write(head)
	o.WriteByte('\n')
	o.Write(body.Bytes())
	return o.Bytes(), nil
}

// ReadLibraries reads a library file, or one of the first version.
func ReadLibraries(b []byte) (Libraries, error) {
	if !bytes.HasPrefix(b, []byte(libraryMagic)) {
		sets, err := decodeLegacy(b)
		if err != nil {
			return Libraries{}, fmt.Errorf("neither a library file nor one of the first version: %w", err)
		}
		return NewLibraries(sets, LibraryInfo{Origin: OriginLegacy, Worth: catalogueWorth}), nil
	}
	r := bufio.NewReader(bytes.NewReader(b[len(libraryMagic):]))
	line, err := r.ReadBytes('\n')
	if err != nil {
		return Libraries{}, fmt.Errorf("library header: %w", err)
	}
	var info LibraryInfo
	if err := json.Unmarshal(line, &info); err != nil {
		return Libraries{}, fmt.Errorf("library header: %w", err)
	}
	if info.Format != LibraryFormat || info.Bins != posBins || info.Sides != azBins || info.Elevations != elBins || info.Spread != spread {
		return Libraries{}, fmt.Errorf("library %s is of format %d with %d bins, %d sides and %d elevations; this program reads format %d with %d, %d and %d",
			info.ID, info.Format, info.Bins, info.Sides, info.Elevations, LibraryFormat, posBins, azBins, elBins)
	}
	body := b[len(libraryMagic)+len(line):]
	per := 4 * (4 + posBins) * azBins * elBins
	if len(body) != per*len(info.Classes)*len(info.Bandwidths) {
		return Libraries{}, fmt.Errorf("library %s has %d bytes of pages, not %d", info.ID, len(body), per*len(info.Classes)*len(info.Bandwidths))
	}
	if id := libraryID(&info, body); id != info.ID {
		return Libraries{}, fmt.Errorf("library %s is damaged: its pages sum to %s", info.ID, id)
	}
	// Classes are found by name: a class that this program does not know is
	// left out, and one that the file lacks knows nothing.
	at := map[string]int{}
	for i, c := range Classes[:len(Classes)-1] {
		at[c.ID] = i
	}
	var sets []*Library
	f := func(i int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(body[4*i:])) }
	k := 0
	for _, bw := range info.Bandwidths {
		s := &Library{Bandwidth: bw, Pages: make([][elBins][azBins]Page, len(Classes)-1)}
		for c := range s.Pages {
			for e := range elBins {
				for a := range azBins {
					s.Pages[c][e][a] = Page{Mean: 10, SD: 15}
				}
			}
		}
		for _, name := range info.Classes {
			c, ok := at[name]
			for e := range elBins {
				for a := range azBins {
					if ok {
						p := &s.Pages[c][e][a]
						p.Mean, p.SD, p.N, p.Taught = float64(f(k)), float64(f(k+1)), float64(f(k+2)), float64(f(k+3))
						for i := range p.Shape {
							p.Shape[i] = f(k + 4 + i)
						}
					}
					k += 4 + posBins
				}
			}
		}
		sets = append(sets, s)
	}
	l := Libraries{Info: info, Sets: sets}
	if strings.Join(info.Classes, " ") != strings.Join(classNames(), " ") {
		l = NewLibraries(sets, info) // another list of classes: the numbers that count here are others
	}
	return l, nil
}

func f32(x float64) float64 { return float64(float32(x)) }

func classNames() []string {
	var o []string
	for _, c := range Classes[:len(Classes)-1] {
		o = append(o, c.ID)
	}
	return o
}

// Describe is a line on a library, for people.
func (l Libraries) Describe() string {
	s := fmt.Sprintf("library %s: %s", l.Info.ID, l.Info.Origin)
	if l.Info.Parent != "" {
		s += " from " + l.Info.Parent
	}
	return s + fmt.Sprintf(", %.0f looks taught, %d bandwidths, %d classes", l.Info.Looks, len(l.Sets), len(l.Info.Classes))
}
