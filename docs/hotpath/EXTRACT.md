# Single-look HRR features for the hot path

`internal/hrr` reads the high range resolution (HRR) profile of one MTI detection and measures what it says about
the target: how long it is along the line of sight, where its bright points lie, how its energy is spread, and
whether it is noise at all. It uses one look only, needs nothing but the detection (and the track's course, for the
length), allocates only its result, and costs 7 to 70 µs a detection on one core. Every measure that a tracker may
take as a measurement comes with a variance. This page says what each feature is, how it is computed (formulas, so
that the C++ tracker can build the same), what it costs and how well it does on the test recording.

Multi-look work (several looks of one entity in the fusion layer) is elsewhere; it imports this package.

## The API

| Go | What it gives |
|---|---|
| `hrr.Prepare(d, aspectDeg, grazingDeg) Look` | the profile in linear power, the noise of one bin, bin spacing, resolution, the target's bins `[First, Last]` and strongest bin `Top`, aspect (NaN if unknown; set `AspectSD` from the course's sigma), grazing, mode, SNR, RCS |
| `hrr.Extract(&l) Features` | the classical features below, with variances |
| `hrr.NoiseRules(&l)`, `hrr.Rules(&l, &f)` | a score of noise by six hand rules, 0 to 1 |
| `hrr.NoiseProb(&l)`, `hrr.NoiseModel.Prob(&l, &f)`, `.ProbAt(&l, &f, prior)` | a calibrated probability of noise (logistic regression), and the same at another share of noise |
| `hrr.Chip(&l) []float32`, `hrr.Side(&l) []float32`, `l.Scale()`, `l.ChipMetres()` | the fixed input of a learned model and what goes beside it |
| `hrr.Default.Projection(mode, a, g)`, `hrr.Default.Gain(&l)` | the box model, for a tracker that keeps length in its state |
| `fusion hrr-dump -i REC.gob.zst [-hours H] -o DIR` | all of it for every MTI detection, as NumPy files, with the truth beside it |

The models fitted on the base recording are plain JSON in `internal/hrr/models/` (`length.json`, `noiseprob.json`),
embedded in the program; `scripts/hotpath/fit_length.py` and `fit_noise.py` make them from a dump.

## Preparing a look

The profile comes in dBsm per bin, nearest first. Each bin becomes linear power `p[i] = 10^(dB/10)`, and the noise of
one bin `N = 10^(noise_dbsm/10)`. The radar's bins are 0.167 m (ground mode), 0.333 m (air) and 0.666 m (maritime),
1.78 bins to a resolution cell (`resolution_m`, the half-power width of a point).

**The target's bins** are found as the radar itself places a target: from the strongest bin `Top`, walk outwards and
keep every bin above `least = max(4.6 N, p[Top] / 1000)`, stepping across runs of weaker bins up to a gap. 4.6 N is
passed by noise alone once in ten thousand bins when three intervals are averaged; 30 dB below the peak keeps clear of
the window's side lobes (35 dB). The gap in metres is `max(g_mode, min(60, L_rcs / 4))` with `g_mode` = 4 m (ground),
60 m (maritime), 15 m (air) and `L_rcs = min(300, 2.2 √(10^(RCS/10)))`, the length that the strength suggests.
`First` and `Last` are the outermost bins kept. The **centroid** is `Σ i c_i / Σ c_i` over them with
`c_i = max(0, p[i] − N)`.

## The chip, for learned models

128 bins of `max(0, 10 log10(mean power / N))`, with the centroid at bin 64. One chip bin is the mean power of `Scale`
radar bins, `Scale` = 1, 2, 4, ... the least that makes the target (`Last − First + 1` bins) fill at most half the
chip, but never a chip longer than the profile. Bins beyond the profile's ends mirror the profile (bin −1 is bin 0,
bin n is bin n−1), so a short profile does not show a hard edge a model could learn the profile's length from.

Why the radar's own bins: profiles have 128 bins at least in every mode, more only when the target needs them. 128
radar bins are 21 m (ground), 43 m (air), 85 m (maritime): they hold vehicles, small aircraft, boats and noise, the
cases where one look must tell target from noise, at full resolution and with almost nothing made up at the sides.
A fixed window in metres would have made small boats a few bins wide or cut ships in the ground mode. Longer targets
(ships, airliners) are shrunk by powers of two. The scale goes beside the chip (`Side`): mode as one of three, the
natural log of metres per chip bin, SNR, grazing, RCS, its sigma and the noise of one bin. The number of bins of the
profile is left out on purpose: the simulator sizes it from the true target.

## The features

Metres are along the line of sight. `Res` is the resolution, `bin` the bin spacing, `c_i = max(0, p_i − N)` over the
target's bins, `S = Σ c_i`.

### Extent and length

**Extent** `E = (Last − First)·bin − o_near − o_far`, at least 0. `o` is how far an end's bright point spreads past
itself above `least`: with `v` the strongest bin within one resolution cell inwards from that end,
`o = Res/2 · √(log2(v / least))` (0 if `v ≤ least`). A point of power falling off as a bell of half-power width `Res`
stays above a level `r` times below its peak for `Res/2 · √(log2 r)` on either side, so a lone point has `E ≈ 0`.

**Box model.** A target of length L, width W = w·L and height H = h·L at aspect a (0 = bow on) and grazing g
reaches along the line of sight over `P = L·G(a, g)` with

    G(a, g) = (|cos a| + w |sin a|) cos g + h sin g

w and h are per search mode, the median shares of the targets of the mode's domain on the base recording:
ground w = 0.29, h = 0.32; maritime w = 0.17, h = 0.19; air w = 0.93 (wingspan), h = 0.31.

**What the radar sees.** Ends of a target often lie below the noise, the more so the weaker it is, so on average
`E = Gain · P` with `Gain = Seen(SNR) · Facing(a)`. Both are tables fitted on the base recording (straight lines
between knots, ends held): Seen rises with SNR from about 0.15 at 19 dB to 0.75 to 0.8 above 35 dB (ground and
maritime; air stays near 0.45 to 0.5, as the box over-states an aircraft's cross shape); Facing is about 0.64 bow on
in the ground mode (vehicles seen ends on show little of themselves), near 1 elsewhere. The spread of E about that is

    var(E) = Floor² + (Spread(SNR) · max(E / Gain, Least))²

with Floor half a resolution cell (0.15, 0.6, 0.3 m), Least the least P to take it at (4, 8, 8 m) so that a zero
extent is not taken as certain, and Spread(SNR) a table (0.2 to 0.25 of P at low SNR; 0.06 to 0.2 at high SNR).

**Length** `L = E / (Gain · G)`, with

    var(L) = var(E) / (Gain G)² + L² var(G) / G²
    var(G) = (dG/da)² σa² + (sin a cos g)² σw² + (sin g)² σh²
    dG/da  = (−sign(cos a) sin a + w cos a) cos g          (a in radians, 0 to π)

σa is the aspect's sigma from the track's course, σw and σh the spread of the shares among classes (ground 0.13,
0.06; maritime 0.08, 0.09; air 0.39, 0.06). Ends on, G ≈ 1 and the extent gives the length; broadside, G = w cos g:
the extent gives the width, the length follows only through w, and both terms of the variance blow up.

For a tracker that keeps length in its state, the same model is a linear measurement: `z = E`,
`H = Gain · G(a, g)`, `R = var(E)` (plus `(Gain · L · sin a cos g · σw)²` for the doubt of w). Near broadside H is
small and the filter learns little, as it should. `Features.Gain` and `Default.Projection` give H.

**Length without aspect** (`MinLength`): a bound, the length that E needs if the look showed as much of the target as
looks seldom do (`Seen · max Facing + 2 Spread`) at the aspect where the box reaches furthest
(`G_max = √(1 + w²) cos g + h sin g`). The true length is shorter in 1 to 2 % of looks.

### Bright points

A **peak** is a target bin above `least` that is the strongest within one resolution cell (`round(Res/bin)` bins)
on either side, the first of equals winning. `Peaks` counts those within 10 dB of the strongest, `AllPeaks` those
within 30 dB. `PeakAt` are the strongest three's places in metres from `First` (NaN if missing), `Spacing` the
distance between the strongest two, `Span` between the outermost of the strongest three. `TopShare` is the share of
S within one resolution cell of `Top`: 1 for a point.

### Shape numbers

Over the target's bins, with x in bins from `First`, μ = Σ c x / S, m_k = Σ c (x − μ)^k / S:

- `Spread` = `√(12 m_2) · bin − Res`, at least 0: the length of an evenly bright target that spreads its energy as far.
- `Skew` = m_3 / m_2^1.5 (positive: brightest near the radar with a tail away); `Kurtosis` = m_4 / m_2² (1.8 for an
  even box, 3 a bell, more for one bright point); both 0 and 1 when m_2 = 0.
- `Entropy` = −Σ (c/S) ln(c/S) / ln(n), n the number of target bins (0 if n = 1): 1 is even.
- `Symmetry` = Σ c_i c_j / Σ c_i², j = round(2·(First + μ) − i) the mirror bin (0 outside the target).
- `Fill` = share of target bins above 4.6 N; `TopSNR` = 10 log10(p[Top] / N).

Over the whole profile (n bins, T = Σ p):

- `PeakToMean` = 10 log10(p[Top] · n / T); `AboveShare` = share of bins above 4.6 N;
- `Inside` = S / Σ max(0, p − N) over all bins: how much of the energy above noise is in the target;
- `Flatness` = −Σ (p/T) ln(p/T) / ln(n): 1 is flat, as noise is.

The shape numbers have no variance model of their own yet: their spread between looks of one entity is in the
results (`rcs.between_looks`), and a tracker should take them as a constant measurement noise per mode from there.

## Noise

### Rules (`NoiseRules`)

The share of six rules that hold, each something a person sees at once on a chip of noise. Thresholds lie between
the 95th percentile of noise and the 5th of targets on the base recording, alike in all modes:

1. No length: `E ≤ Res / 2`.
2. At most one bright point: `AllPeaks ≤ 1`.
3. Nothing stands out of the chip: `PeakToMean < 8 dB` (targets stand 10 dB or more above their chip).
4. The strongest bin is weak: `TopSNR < 9 dB` (the detection passed on energy summed over a cell, not on a point).
5. The energy is not in one place: `Inside < 0.5`.
6. The chip is even: `Flatness > 0.94`.

### Probability (`NoiseProb`)

A logistic regression for each search mode: `p = 1 / (1 + e^−z)`, `z = b + Σ β_k (x_k − mean_k) / scale_k`, over
log(1 + Extent), log(1 + AllPeaks), PeakToMean, TopSNR, Inside, Flatness, AboveShare, log(1 + Kurtosis), Symmetry,
TopShare, Entropy, Fill and the rules' score, plus the squares of log(1 + Extent), TopSNR, PeakToMean,
log(1 + AllPeaks), TopShare, Flatness and Inside, and the products TopShare·TopSNR, log(1 + Extent)·Flatness,
log(1 + AllPeaks)·TopSNR and Symmetry·TopSNR; NaN inputs take the mean. The squares and products let the
regression bend, as noise is either very short (sea spikes, turbines, receiver noise) or very even (coast, land and
rain clutter) and targets lie between: on held-out hours of the base noise recording they raise the area under the
ROC from 0.971 to 0.983 and the noise dropped at 1 % of targets lost from 52 to 68 %. Coefficients, means and scales
are in `models/noiseprob.json`, fitted on `noise-s3-r1` (seed 3, the simulator's seven kinds of noise, one noise
detection for each true one). SNR, RCS and range rate are left out on purpose: they are not the profile, and the
simulator's noise was made to differ from targets in them by design (receiver noise just over the threshold, clutter
at rates just above the least speed), which a real radar's clutter need not follow. With them the area rises only to
0.984 (clutter discretes gain most: 0.78 to 0.85).

The probability is calibrated for the share of noise it was fitted on (`Prior` per mode in the JSON). Where noise is
commoner or rarer, move the log odds: `z' = z + logit(π') − logit(π)`, with `π'` the new share; with R noise
detections for each true one, `π' = R / (1 + R)` (`ProbAt` does this). A tracker that drops looks should rather fix
the share of true detections it is willing to lose and take the threshold from the operating points below.

## Cost

Single thread, this machine (shared with other jobs), `go test -bench . ./internal/hrr` on synthetic profiles:

| bins | Prepare | Extract | Chip | NoiseProb from features | all (Prepare + Extract + Rules + Prob) |
|---|---|---|---|---|---|
| 128 | 3.8 µs | 6.0 µs | 7.4 µs | 0.09 µs | 7.3 µs |
| 256 | 6.3 µs | 8.5 µs | 3.2 µs | 0.09 µs | 12.7 µs |
| 640 | 9.0 µs | 18.6 µs | 3.7 µs | 0.09 µs | 27.4 µs |
| 2048 | 24.6 µs | 55.6 µs | 8.1 µs | 1.1 µs | 68.6 µs |

Most profiles have 128 to 256 bins, so about 10 µs a detection, 1 % of the 1 ms guideline. The cost is the
conversion from dB (one exp a bin) and three passes over the bins; all are linear in the bins. Dumping the 12 h base
recording (231 512 detections, twice the features) takes 6 s.

## How well it works (test recording s7, current simulator)

`scripts/hotpath/extract_eval.py` on the dump of s7 (226 583 detections, 11 866 noise); results in
`docs/hotpath/results/extract-s7.json`, figures in `docs/hotpath/plots/extract-*.png`. This recording has the old
simulator's noise only (receiver false alarms and a few sea spikes); the new noise kinds follow at the end of this
section.

**Length** (true aspect given; with the aspect 10° off in brackets):

| mode | median abs error / true length | within 1σ | within 2σ |
|---|---|---|---|
| ground | 0.41 (0.45) | 0.76 (0.74) | 0.91 (0.89) |
| maritime | 0.09 (0.15) | 0.79 (0.74) | 0.94 (0.91) |
| air | 0.20 (0.20) | 0.75 (0.76) | 0.86 (0.87) |

![length by aspect](plots/extract-length-aspect.png)

Ships are measured well: 7 to 9 % error from bow on to 45°, 15 % broadside, and the stated sigma grows from 10 % to
28 % as it should (60 % broadside when the aspect is 10° off). Vehicles in the ground mode are not: 30 to 40 %
error at best and 75 % bow on, because a vehicle shows a very different share of itself from look to look (Seen's
spread is as large as Seen at low SNR). Aircraft are in between, worst broadside (43 %), where the wingspan share w
varies most between types. The sigma covers the error somewhat better than a Gaussian within 1σ and somewhat worse
within 2σ (heavy tails): a tracker should gate on it with some margin.

![length by class](plots/extract-length-class.png)

By class, broadside looks of mid-size targets (20 to 70 m: fishing and patrol boats, aircraft) come out 1.5 to 3
times too long: their width share is well above the mode's w. Their stated sigma is large too, but this is where a
class-aware w (from the fusion's class belief) would help most.

**Bright points** grow with size: one for noise, 2 for cars, 3 for trucks, 5 for tractor-trailers, 7 to 12 for
airliners and widebodies, 10 to 40 for ships (within 10 dB of the strongest). In the maritime mode the count barely
separates anything below 45 m (2 to 4 for all), as its bins are 0.67 m.

![peaks](plots/extract-peaks.png)

**Noise** (area under the ROC, then the share of noise dropped when 0.1 %, 1 % and 5 % of true detections may be
lost):

| mode | AUC rules | AUC probability | probability: noise dropped at 0.1 / 1 / 5 % loss |
|---|---|---|---|
| ground | 0.979 | 0.992 | 16 / 75 / 99 % |
| maritime | 0.985 | 0.997 | 52 / 93 / 100 % |
| air | 0.994 | 0.997 | 35 / 96 / 100 % |

The probability is well calibrated on the test recording (expected calibration error 0.001 to 0.004). The old
simulator's noise is easy (a flat chip with nothing standing out), so this is an upper bound.

![noise roc](plots/extract-noise-roc.png) ![features](plots/extract-noise-auc.png)
![calibration](plots/extract-noise-calibration.png)

**RCS against aspect and between looks.** One look's RCS lies 2.7 dB (maritime) to 4 dB (ground, air) from the
entity's own mean, one sigma, with lobes by aspect. Between two looks of one entity less than 5 minutes apart, RCS
changes by 2.0 dB (maritime, same sensor) to 2.9 dB (another sensor), 3.4 to 4.1 dB in the ground mode. The
aspect-corrected length changes less between sensors than the raw extent (maritime: 36 m against 44 m), which is the
point of the aspect correction. As a ratio of the spread between entities to the change between looks, RCS still
separates ships well (4 to 6) because ships differ in size by orders of magnitude; among entities of one class it
would not. Kurtosis, entropy and peak-to-mean change between looks as much as they differ between entities: they say
noise or not, not which entity.

![rcs by aspect](plots/extract-rcs-aspect.png) ![stability](plots/extract-stability.png)

**Noise, with the simulator's seven noise kinds** (recording s7 at 1x noise, multi-int-sim 05287a0, 203,986 detections,
100,669 of them noise; the noise model refitted on s3 at 1x; `docs/hotpath/results/extract-noise-s7-r1.json`):

| mode | AUC rules | AUC probability | probability: noise dropped at 0.1 / 1 / 5 % loss | rules: at 0.1 / 1 / 5 % loss |
|---|---|---|---|---|
| ground | 0.910 | 0.977 | 33 / 71 / 93 % | 0 / 0 / 44 % |
| maritime | 0.860 | 0.972 | 20 / 47 / 80 % | 0 / 23 / 68 % |
| air | 0.993 | 0.997 | 41 / 94 / 99 % | 0 / 78 / 98 % |

The new noise is much harder than the old: at 1 % loss the probability drops 47 % of maritime noise, against 93 %
before. Calibration stays fair (expected calibration error 0.003 to 0.022). What it misses is mostly sea spikes,
clutter discretes and wind turbines, which are made to look like small targets; the chip network of
`internal/hrr/nn` does much better on the rest (REPORT.md, section 3, has the table by kind).

## What is weak or not done

- Length in the ground mode is poor (median error 30 to 75 %): vehicles' ends are lost at the SNR they are seen at.
- The box model takes one w and h per mode. A class-aware w, h from the fusion's class belief would fix broadside
  looks of boats and aircraft.
- Shape numbers have no variance model of their own, only the spread between looks in the results.
- Seen, Facing and Spread are fitted on the simulator's signature models; a real radar needs them refitted from its own
  labelled looks (the fit scripts take any dump).
- The noise model is fitted to the noise the simulator makes. It will be as good as that noise is real.

## Reproduce

    go build -o fusion ./cmd/fusion
    ./fusion hrr-dump -i recordings/s3-12h.gob.zst -o dumps/s3
    scripts/hotpath/fit_length.py --dump dumps/s3 --out internal/hrr/models/length.json
    scripts/hotpath/fit_noise.py --dump dumps/s3 --out internal/hrr/models/noiseprob.json
    go build -o fusion ./cmd/fusion && ./fusion hrr-dump -i recordings/s7-12h.gob.zst -o dumps/s7
    GOMAXPROCS=1 go test -run XXX -bench . ./internal/hrr > bench.txt
    scripts/hotpath/extract_eval.py --dump dumps/s7 --bench bench.txt --out extract.json
    docs/hotpath/extract_plots.py --results extract.json --out docs/hotpath/plots
