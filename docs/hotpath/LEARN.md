# Learned single-look models on HRR chips

A small convolutional network (CNN) reads the HRR profile of one radar detection and
says, at once:

- how likely the detection is **noise** (no entity behind it), calibrated so that it can be
  moved to any mix of noise and targets;
- its **class** (the 26 classes of `internal/class`);
- the **log of its length** with a variance, for the tracker to take as a measurement;
- a 16-number **embedding** of unit length: looks of the same entity should lie closer
  than looks of two entities of the same class.

It is trained offline in Python (PyTorch, on a CPU), written to an ONNX file for ONNX
Runtime (the C++ tracker) and to a plain weight file for Go, and run in Go without cgo
(`internal/hrr/nn`). Two classical models on the hand-made features of
`internal/hrr` (logistic regression and gradient-boosted trees) and the SNR alone are
judged beside it, so that this note can say what the network adds.

## Results

The shipped model (`internal/hrr/models/cnn.onnx` and `cnn.hnn`, version `cnn-18eeb6f57d9b`) was trained on the dump
of the base recording with 1 noise detection for each true one (`noise-s3-r1`, seven kinds of noise, simulator commit
05287a0). It was judged on the test recording at the same ratio (`noise-s7-r1`: 204,000 detections, 101,000 of them
noise). Numbers are from `scripts/hrr/evaluate.py`'s noise part, rerun with the shipped ONNX file.

**Noise**: the share of noise dropped when 1 % of true detections may be lost, and the AUC:

| Search mode | CNN | Logistic (`hrr.NoiseProb`) | Hand rules | SNR alone |
|---|---|---|---|---|
| ground | **91 %** (0.994) | 71 % (0.977) | 0 % (0.910) | 8 % (0.759) |
| maritime | **71 %** (0.989) | 47 % (0.972) | 23 % (0.860) | 27 % (0.928) |
| air | **97 %** (0.998) | 94 % (0.997) | 78 % (0.993) | 27 % (0.975) |

At 0.1 % loss of true detections the CNN still drops 69 % (ground), 39 % (maritime) and 67 % (air). By kind, it drops
99 % of rain and coast clutter, 93 to 94 % of receiver false alarms and land clutter, 53 % of sea spikes, 25 % of
target-like clutter discretes and 15 % of wind turbines. The last three are made to look like small targets, and one
look cannot tell them apart. Their places (fixed for turbines and discretes, moving downwind for spikes) can.

**The other heads**, on the validation part of the base recording (the last quarter of its hours): class right for
72 % of true looks (26 classes, one look), noise loss 0.107 (binary cross-entropy), noise AUC 0.993. The temperatures
of calibration are 0.76 (noise) and 0.75 (class). The class, length and embedding heads were not judged on the test
recording: the run that would have done it was cut when the machine restarted.

**Cost** on one thread: 53 µs per chip in ONNX Runtime, 0.34 ms in the pure-Go runner (no cgo, no allocation per
chip). The Go runner matches ONNX Runtime to 1e-5 on the golden chips (`internal/hrr/nn/testdata/golden-cnn.json`).

## Data

`fusion hrr-dump` (agent extract, `internal/fusion/lab/hrrdump.go`) writes one row per
detection of a recording that has a profile:

| File | What |
|---|---|
| `chips.npy` [N, 128] | the chip: `hrr.Chip`, see below |
| `side.npy` [N, 9] | `hrr.Side`: search mode as three 0/1, ln(metres per chip bin), SNR dB, grazing deg, RCS dBsm, RCS sigma dB, noise dBsm |
| `feats.npy` [N, 23] | the classical features of `hrr.Extract` (extent, peaks, spacing, fill, entropy, ...) |
| `meta.csv` | truth for training and judging: noise or not, kind of noise, entity, class, length, true aspect, sensor, time |

**The chip** (`internal/hrr/chip.go`): 128 values of dB above the mean noise of a bin,
at least 0, with the middle of the target's energy at bin 64. One chip bin is the mean
power of 1, 2, 4, ... of the radar's bins, the fewest that make the target fill at most
half the chip; the side input ln(metres per chip bin) tells the network which. Bins beyond
the profile mirror it. The network is fed exactly this chip: every other scaling is
inside the model files.

Recordings: seed 3 is the base (train and tune only), seed 7 the test (read only by
`evaluate.py`). Training uses the first 75 % of the base recording by time; the last 25 %
chooses the epoch, calibrates, and sets the thresholds that the test then uses.

## The network

| Layer | Shape out (128-bin chip) |
|---|---|
| scale: (chip − mean) / sd of the training chips | 1 × 128 |
| conv 7 taps, 16 channels, ReLU; max pool 2 | 16 × 64 |
| conv 5 taps, 32 channels, ReLU; max pool 2 | 32 × 32 |
| conv 3 taps, 32 channels, ReLU | 32 × 32 |
| mean and max of each channel, then the 9 side inputs | 73 |
| dense 64, ReLU | 64 |
| heads: noise 1, class 26, length 2 (mean, log variance), embedding 16 | |

13,565 weights; batch norm is folded into the convolutions when exported. About 0.28
million multiply-adds per chip.

**Training** (`scripts/hrr/train.py`). Each step draws 128 true looks as 32 entities of
4 classes with 4 looks each, 64 more true looks at random, and as many noise looks as
true ones; the kinds of noise are drawn in proportion to the square root of their counts,
so that rare kinds are not drowned. The losses are added: binary cross-entropy for noise,
cross-entropy for class, a Gaussian negative log likelihood for the log length
(the network predicts a mean and a log variance, so it learns to say when it cannot
know, such as broadside), and a supervised contrastive loss on entity IDs for the
embedding (weights 1, 1, 0.5, 0.5). Chips are moved by up to 2 bins at random. AdamW,
one-cycle learning rate 3e-3, 20 to 25 epochs, the epoch with the best validation loss is
kept. Seeds are fixed.

**Calibration.** Because each step holds as many noise as true looks, the noise logit
learns the log likelihood ratio of noise. A temperature is then fitted on the last 25 % of
the base recording with both labels weighted to the same total, so `NoiseLogit` is the
calibrated log odds **at even odds**, one noise detection per true one. For a mix of `r`
noise detections per true one, add ln r: `p = 1 / (1 + exp(−(NoiseLogit + ln r)))`
(`Output.NoiseProbAt(r)` in Go; at r = 10 add 2.303). This holds as long as the kinds of
noise come in about the same proportions at the other ratio. A threshold on the logit
drops the same detections at any ratio; only what the probability means changes. The
class head gets its own temperature.

The aspect variant (`-variant aspect`) also takes what the tracker believes of the aspect
as four more side inputs: |cos|, |sin| of the aspect from the track's course, its sigma
over 90°, and whether there is a course at all (`nn.AspectInputs`). It is trained with the
true aspect plus an error of a sigma drawn between 2° and 45°, and no course a quarter of
the time. The true aspect is never an input otherwise; it is used only to judge.

## Files and API

| Path | What |
|---|---|
| `scripts/hrr/train.py` | trains; writes `model.pt` and `info.json` |
| `scripts/hrr/export.py` | writes `internal/hrr/models/<name>.onnx` and `<name>.hnn`, checks ONNX against torch, writes the Go golden test data |
| `scripts/hrr/baselines.py` | logistic regression and boosted trees on the features |
| `scripts/hrr/evaluate.py` | judges everything on the test dump; writes the JSON the plots read |
| `docs/hotpath/learn_plots.py` | the plots here |
| `internal/hrr/models` | the model files; Go builds in the `.hnn` files |
| `internal/hrr/nn` | Go inference |

In Go:

```go
m := nn.Default()                     // the shipped model, loaded once; safe for many goroutines
look := hrr.Prepare(d, math.NaN(), d.Grazing)
o := m.Run(hrr.Chip(&look), hrr.Side(&look))
// o.NoiseLogit, o.NoiseProb (even odds), o.NoiseProbAt(r)
// o.Classes (probabilities of m.Classes), o.LogLength, o.LogLengthVar, o.Embedding (unit length)
// m.Version, such as "cnn-ad0e6c60fc40", names the weights: put it beside what the outputs feed
```

`nn.Named(name)` loads another built-in model, `nn.LoadFile(path)` one from disk. `Run`
panics if the chip or side is not of the model's length (`m.ChipLen`, `m.SideLen`);
`RunInto` reuses the output's slices and does not allocate.

The `.hnn` file: the bytes `HRRNN1\n`, a little-endian uint32 length of a JSON header,
the header, zero bytes up to a multiple of 4, then the weights as little-endian float32.
The header names the ops in order (`affine`, `conv1d`, `maxpool`, `avgpool`,
`globalpool`, then `dense` neck and heads) with the offset and shape of their weights,
and the chip version, side names, classes and calibration.

## For the C++ tracker

- ONNX Runtime 1.16 or later, opset 17, CPU provider. File `internal/hrr/models/cnn.onnx`.
- Inputs: `chip` float32 [B, 1, 128], the chip exactly as `hrr.Chip` makes it (above);
  `side` float32 [B, 9] in the order of `hrr.SideNames`, raw (not scaled): mode one-hot,
  ln(metres per chip bin), SNR dB, grazing deg, RCS dBsm, RCS sigma dB, noise dBsm.
- Outputs: `noise_logit` [B] (calibrated at even odds), `noise_prob` [B], `class_prob`
  [B, 26] (order in the metadata `classes`), `log_length` [B] (ln metres),
  `log_length_var` [B], `embedding` [B, 16] (unit length).
- Metadata (`metadata_props`): `version` (the same as Go's `Model.Version`),
  `chip_version`, `side_names`, `classes`, `variant`.
- One chip takes about 36 µs in ONNX Runtime on one thread, and about 155 µs in the
  plain Go here (Go has no SIMD in this code); batching a dwell's detections is cheaper.
- Thresholds: see the operating points above; they are on `noise_logit` and do not
  depend on the mix of noise.

## Retrain offline

No network is needed; Python 3 with numpy, pandas, scikit-learn, PyTorch (CPU),
onnx and onnxruntime.

```sh
# dumps of the base and test recordings (Go)
fusion hrr-dump -i base.gob.zst -o /data/hrr/base
fusion hrr-dump -i test.gob.zst -o /data/hrr/test
# train (about 10 to 15 minutes on two cores), export, check Go against ONNX Runtime
nice -n 10 python3 scripts/hrr/train.py -data /data/hrr/base -out /data/models/cnn
python3 scripts/hrr/export.py -model /data/models/cnn -name cnn -golden /data/hrr/base
go test ./internal/hrr/...
GOMAXPROCS=1 go test -run x -bench . -cpu 1 ./internal/hrr/nn > bench.txt
# judge on the test dump, and draw
nice -n 10 python3 scripts/hrr/evaluate.py -train /data/hrr/base -test /data/hrr/test \
    -models cnn=/data/models/cnn -baselines /data/models/baselines -bench bench.txt -o learn.json
python3 docs/hotpath/learn_plots.py learn.json docs/hotpath/plots
```

## Limits

- **Simulated data only.** The chips, the noise and the classes are those of multi-int-sim.
  A network that is near perfect here has learned the simulator's noise models, which are
  simpler than the sea, the land and the receiver. Before use on real data it must be
  trained again on real HRR.
- **Retraining on real 4607 HRR.** The dump needs per detection: the profile in dB, its
  bin spacing and resolution, the noise of a bin, SNR, RCS and grazing, which the
  STANAG 4607 HRR segment and the dwell carry, and a label. Labels would come from
  detections associated with AIS or ADS-B self reports (true, with class and length)
  and from detections that no confirmed track ever takes far from any track (noise, with
  care: slow or dim targets hide in them). The chip must be made the same way
  (`hrr.Chip`); the network is small enough to train on a few tens of thousands of
  labelled looks, and the classes would be those that the labels give.
- The embedding and the length are as good as one look can be; the fusion layer gets
  more from many looks (the multi-look thread).
