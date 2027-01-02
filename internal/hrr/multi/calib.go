package multi

import _ "embed"

// What was fit on seed 3 (dev3): see calib/README.md.
var (
	//go:embed calib/models.json
	calibModels []byte
	//go:embed calib/rcs.json
	calibRCS []byte
)
