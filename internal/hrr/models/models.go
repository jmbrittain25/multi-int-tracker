// Package models holds the trained networks that read HRR chips, as files.
//
// Each model is two files of the same weights: <name>.hnn for Go
// (internal/hrr/nn) and <name>.onnx for ONNX Runtime, such as a C++ tracker
// uses. scripts/hrr/export.py writes both; docs/hotpath/LEARN.md says how to
// train them again. Only the .hnn files are built into Go programs.
package models

import (
	"embed"
	"io/fs"
	"sort"
	"strings"
)

//go:embed *.hnn
var files embed.FS

// Default is the model that nn.Default loads.
const Default = "cnn"

// Get gives the .hnn file of a model by its name, such as "cnn".
func Get(name string) ([]byte, error) {
	return files.ReadFile(name + ".hnn")
}

// Names lists the models that are built in.
func Names() []string {
	var out []string
	es, _ := fs.ReadDir(files, ".")
	for _, e := range es {
		if n, ok := strings.CutSuffix(e.Name(), ".hnn"); ok {
			out = append(out, n)
		}
	}
	sort.Strings(out)
	return out
}
