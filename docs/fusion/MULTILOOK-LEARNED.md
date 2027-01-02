# Learned multi-look extractors

*First version. Simulated data only. Trained on seed 3 (85 % of its entities; the other 15 %
held out for early stopping and calibration), tested once on seed 7. Today's noise (about 5 %
false alarms, one boosted cell); the noisier recordings are not in this version.*

Two nets read the radar looks of one candidate entity (a pass, a window of 30 minutes, or the
truth grouping of scripts/multilook/groups.py):

- **learned-single**: a small 1D CNN reads each look alone and gives its class, log length, log
  width (each with a variance) and the chance that it is noise. Over a set, the looks are summed
  naively: log likelihoods add, sizes are averaged by inverse variance, each look weighed by the
  chance that it is not noise. This is the learned single-look baseline.
- **learned**: the same CNN gives each look a token; two layers of attention let every look see
  the others (the tokens carry the aspect, grazing, bandwidth and the rest of the geometry);
  the set is pooled and gives class, length and width with variances, an identity embedding, and
  for each look the chance that it is noise, judged with the others.

Both run in the fusion from Go (internal/hrr/setnet, no cgo) as `multi.Extractor`s registered
as "learned" and "learned-single"; the ONNX files beside them are the same nets for the C++
team.

## The chip

Each look becomes a chip of 6 x 64 numbers, centred on the centroid of the bins that stood out
(more than 4.6 times the noise, within 200 m of the measured range), at three fixed scales:
0.375 m a cell (24 m in all), 1.5 m (96 m) and 6 m (384 m). Each scale has two channels: log10
of the mean power over noise, and the power above noise as a share of the strongest cell.

Why fixed scales: metres stay metres, so the net reads length straight off the chip, and a car
(4.6 m) and a container ship (290 m) each have a scale that suits them. Scaling one chip by the
measured extent would make the extent a number to trust and would lose the fine structure of
small targets.

The simulator sizes its chips by the **true** extent of the target (a multiple of 64 bins that
holds all of it). A net that read the edge of the chip would learn the truth. So the chip keeps
only the bins from the first to the last that stood out, widened by two resolutions and a tenth
of that extent; outside, it holds the mean noise.

Each look also gives 13 numbers: sine and cosine of the folded aspect, the aspect sigma,
grazing, log2 of the bandwidth, RCS, SNR, the noise floor, log |range rate|, the search mode
(one-hot) and the log of the measured extent. The nets normalise them with the means of the
training data.

## How they were taught

- Seed 3 only. 15 % of entities (by entity, so no entity is in both) are held out for early
  stopping and for the calibration of variances and of Same.
- Class balance: looks and groups are drawn with weight n^-0.6 for a class seen n times. The
  prior that the nets then hold is counted as they learn (the classes they were shown), and the
  extractors give log posterior less that prior, so the fusion adds its own.
- Noise: the tracker keeps few false alarms (42 of 96,000 tracked looks in seed 3), so false
  alarms that no track took are put into sets at random: of the set's mode, with a random aspect
  and the course doubt of the set's looks. Some sets are noise only.
- The set net sees sets of 1 to 32 looks: whole groups of all kinds, and random subsets of them.
  Identity: each batch holds 24 entities, three of each of eight classes (so most negatives are
  of the same class), each with two windows apart in time; InfoNCE over the batch.
- Same is a logistic fit on pairs of window groups of seed 3 whose first group is of a held-out
  entity: similarity of embeddings (set net only), agreement of class, and the squared
  differences of log length and log width over their variances. It gives a log likelihood ratio
  (the log odds of the pairs it was fitted on are taken off).

## How to run it again

    W=/home/user/work; L=$W/learned; S=scripts/multilook
    python3 $S/data.py $W/dev3.npz $L/dev3-looks.npz          # chips, about 1 minute a file
    python3 $S/data.py $W/dev7.npz $L/dev7-looks.npz
    python3 $S/learned_train.py single $L/single.pt 10000      # about 5 minutes, 2 threads
    INIT=$L/single.pt python3 $S/learned_train.py set $L/set.pt 7000   # 20 to 40 minutes; resumes if stopped
    python3 $S/learned_calibrate.py $L/single.pt $L/single-cal.pt       # variances, on held-out seed 3
    python3 $S/learned_calibrate.py $L/set.pt.last $L/set-cal.pt
    python3 $S/learned_eval.py $L/pred $L/single-cal.pt $L/set-cal.pt   # seed 7
    python3 $S/score.py $W/dev7.npz $W/dev7-groups.npz OUT learned-single=$L/pred/learned-single.npz learned=$L/pred/learned.npz
    python3 $S/learned_export.py $L/set-cal.pt learned internal/hrr/setnet/models
    python3 $S/learned_export.py $L/single-cal.pt learned-single internal/hrr/setnet/models
    SETNET_FIXTURES=$L go test ./internal/hrr/setnet/ -v -bench .

TRAIN=n1s3 (and TEST=n1s7) read another recording of the same seeds. score.py is the common
scorer of the multi-look study (the classic extractor's branch).

To use the extractors in a Go program, import the package for its registration:
`import _ "github.com/jmbrittain25/multi-int-tracker/internal/hrr/setnet"`, then
`multi.Lookup("learned")`.
