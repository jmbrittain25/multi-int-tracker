package tracker

import (
	"bytes"
	"os"

	"gopkg.in/yaml.v3"
)

// Load reads settings over the defaults. An empty path gives the defaults.
func Load(path string) (Config, error) {
	c := Defaults()
	if path == "" {
		return c, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return c, err
	}
	d := yaml.NewDecoder(bytes.NewReader(b))
	d.KnownFields(true)
	return c, d.Decode(&c)
}
