package hrr

import (
	"math"

	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// ChipBins is how many bins a chip has: the input of a learned model.
//
// Why 128 bins, and why the radar's own bins. Profiles of the radar have 128 to
// 2048 bins: 128 at least in every mode, more only when the target needs them.
// The bins are 0.17 m in the ground mode (21 m for 128), 0.33 m in the air mode
// (43 m) and 0.67 m in the maritime mode (85 m), each 1.8 bins to a resolution
// cell. Ground vehicles are 4 to 20 m, aircraft 10 to 70 m, ships 5 to 300 m,
// and what the radar sees of them along the line of sight is less. So 128 of
// the radar's own bins hold what matters most at full resolution: vehicles in
// the ground mode, small aircraft in the air mode, boats in the maritime mode,
// and noise in every mode, which is where a single look must tell target from
// noise. Nothing needs to be made up at the sides of most profiles, as they have
// 128 bins or more. Longer targets (ships, airliners, ships seen by the ground
// mode) are shrunk by 2, 4, 8 or more, adding up the power of neighbours, until
// they fill half the chip at most; a window of fixed metres would have made
// small targets a few bins wide in the maritime mode or cut big ones in the
// ground mode. The scale goes to the model beside the chip (Side), as the log of
// metres for each chip bin, with the mode.
const ChipBins = 128

// Scale is how many of the radar's bins make one chip bin: 1, 2, 4 and so on,
// so that the target fills half the chip at most, but the chip is no longer
// than the profile.
func (l *Look) Scale() int {
	if l.Empty() {
		return 1
	}
	k := 1
	for (l.Last-l.First+1) > k*ChipBins/2 && 2*k*ChipBins <= len(l.Power) {
		k *= 2
	}
	return k
}

// ChipMetres is metres for each chip bin.
func (l *Look) ChipMetres() float64 { return float64(l.Scale()) * l.Bin }

// Chip is the input of a learned model: ChipBins values of dB above the mean
// noise, at least 0, with the middle of the target's energy (Centroid) at bin
// ChipBins/2. Each chip bin is the mean power of Scale bins of the radar. Bins
// beyond the profile mirror the profile at its end (the bin just outside the
// end is the end bin itself), which makes noise look like noise instead of a
// hard edge a model could learn the profile's length from. Without a profile
// the chip is all zero.
func Chip(l *Look) []float32 {
	o := make([]float32, ChipBins)
	if l.Empty() {
		return o
	}
	k := l.Scale()
	start := int(math.Round(l.Centroid())) - k*ChipBins/2
	n := len(l.Power)
	for j := range o {
		s := 0.0
		for i := start + j*k; i < start+(j+1)*k; i++ {
			s += l.Power[mirror(i, n)]
		}
		o[j] = float32(max(0, 10*math.Log10(s/float64(k)/l.Noise)))
	}
	return o
}

// mirror brings a bin beyond a profile of n bins back into it: -1 is 0, n is
// n-1.
func mirror(i, n int) int {
	for i < 0 || i >= n {
		if i < 0 {
			i = -1 - i
		}
		if i >= n {
			i = 2*n - 1 - i
		}
	}
	return i
}

// SideNames names the values of Side, in order.
var SideNames = []string{"mode_ground", "mode_maritime", "mode_air", "log_m_per_chip_bin", "snr_db", "grazing_deg", "rcs_dbsm", "rcs_sigma_db", "noise_dbsm"}

// Side is what a learned model needs beside the chip: the search mode as one of
// three, the natural log of metres for each chip bin, and the detection's SNR,
// grazing, RCS with its sigma, and the noise of one bin.
func Side(l *Look) []float32 {
	o := make([]float32, len(SideNames))
	switch l.Mode {
	case wire.Ground:
		o[0] = 1
	case wire.Maritime:
		o[1] = 1
	case wire.Air:
		o[2] = 1
	}
	o[3] = float32(math.Log(l.ChipMetres()))
	o[4], o[5], o[6], o[7], o[8] = float32(l.SNR), float32(l.Grazing), float32(l.RCS), float32(l.RCSSigma), float32(10*math.Log10(l.Noise))
	return o
}
