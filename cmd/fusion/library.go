package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/fusion"
)

// library makes, converts or describes a library file.
func library(fs *flag.FlagSet, args []string) error {
	in := fs.String("i", "", "labelled looks to learn from, as sim looks writes them; - is standard input")
	from := fs.String("from", "", "a library file, or one that comes with the program (default, taught, simulator, generic), to start from")
	out := fs.String("o", "", "file to write")
	generic := fs.Bool("generic", false, "make the library from physics alone")
	wrong := fs.Float64("wrong", 0, "spoil the library by so many decibels, to test with")
	seed := fs.Uint64("seed", 1, "of the spoiling")
	origin := fs.String("origin", "", "say where the library comes from, instead of what it says")
	note := fs.String("note", "", "a note on the library, for people")
	teach := fs.String("teach", "", "files of looks that the fusion was taught by (eval -teach-looks, or the service), separated by commas: teach the library with them")
	fs.Parse(args)
	var l fusion.Libraries
	var err error
	switch {
	case *generic:
		l = fusion.Generic()
	case *in != "":
		r := os.Stdin
		if *in != "-" {
			if r, err = os.Open(*in); err != nil {
				return err
			}
		}
		if l, err = fusion.BuildLibraries(bufio.NewReaderSize(r, 1<<20)); err != nil {
			return err
		}
	default:
		name := *from
		if name == "" {
			name = "default"
		}
		if l, err = loadLibrary(name); err != nil {
			return err
		}
	}
	if *teach != "" {
		s := fusion.NewStudy(l)
		for _, f := range strings.Split(*teach, ",") {
			b, err := os.ReadFile(f)
			if err != nil {
				return err
			}
			if err := s.Add(b); err != nil {
				return fmt.Errorf("%s: %w", f, err)
			}
		}
		l = s.Libraries()
	}
	if *wrong > 0 {
		l = l.Wrong(*wrong, *seed)
	}
	if *origin != "" {
		l.Info.Origin = *origin
	}
	if *note != "" {
		l.Info.Note = *note
	}
	fmt.Println(l.Describe())
	if *out == "" {
		return nil
	}
	b, err := l.Encode()
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}

// loadLibrary reads a library file, or names one that comes with the program,
// and says how long reading took.
func loadLibrary(name string) (fusion.Libraries, error) {
	if l, ok := fusion.Named(name); ok {
		return l, nil
	}
	b, err := os.ReadFile(name)
	if err != nil {
		return fusion.Libraries{}, err
	}
	began := time.Now()
	l, err := fusion.ReadLibraries(b)
	if err == nil {
		fmt.Fprintf(os.Stderr, "read %s: %d bytes in %.1f ms\n", name, len(b), float64(time.Since(began).Microseconds())/1000)
	}
	return l, err
}

// writeStudy writes the library that a study taught, and the study itself.
func writeStudy(s *fusion.Study, library, looks string) error {
	if library != "" {
		b, err := s.Libraries().Encode()
		if err != nil {
			return err
		}
		if err := os.WriteFile(library, b, 0o644); err != nil {
			return err
		}
	}
	if looks != "" {
		b, err := s.Encode()
		if err != nil {
			return err
		}
		return os.WriteFile(looks, b, 0o644)
	}
	return nil
}
