# Learned multi-look extractors

*First version. Simulated data only. Trained on seed 3 (85 % of its entities; the other 15 %
held out for early stopping and calibration), tested once on seed 7 (dev7, today's noise of
about 5 % false alarms, one boosted cell), and the noise heads also on the newest noise at ratio
0.1 (n0.1s7) without retraining. Scored with the common scorer, scripts/multilook/score.py of
the classic branch. Numbers: docs/fusion/results/multilook/learned/.*

## The answer in short

**Reading the looks of a group together beats reading them one at a time and summing, most of
all for size and when false alarms get into the group.** On the window groups of seed 7 (one
track, 30 minutes), the set net against the single-look net summed naively:

| | single looks, summed | set net |
|---|---|---|
| class right, window groups (ground / maritime / air) | 0.883 (0.841 / 0.970 / 0.898) | **0.903** (0.869 / 0.973 / 0.922) |
| class right, pass groups | 0.844 (0.778 / 0.954 / 0.865) | **0.855** (0.801 / 0.948 / 0.862) |
| class right, truth groups | 0.922 (0.886 / 0.983 / 0.936) | **0.936** (0.914 / 0.983 / 0.923) |
| median length error, window / pass / truth | 0.070 / 0.073 / 0.064 | **0.042 / 0.051 / 0.038** |
| median width error, window / pass / truth | 0.030 / 0.034 / 0.029 | **0.022 / 0.025 / 0.020** |
| class right, window groups with one false alarm added per look | 0.750 (maritime 0.563) | **0.900** (maritime 0.972) |
| noise ROC AUC, looks of window groups (45 false alarms in them) | 0.997 | 0.993 |
| noise ROC AUC, one false alarm added per look | 0.999 | 0.999 |
| joins of window groups, ROC AUC against all negatives | 0.818 | 0.835 |
| the same, negatives weighted to the class mix of the positives | 0.763 | 0.806 |
| the same, only negatives of the same class | 0.513 | 0.516 |
| true joins at 1 % false joins (all / class-balanced / same class) | 0.048 / 0.072 / 0.009 | 0.017 / 0.046 / 0.011 |

*Class right in this file keeps the class mix of seed 3 as the prior of the nets' posterior. With
every class of the domain as likely as the next, as the library and the classic readers are
scored and as the fusion reads `ClassLL`, the Go readers on the same window groups give: single
looks summed 0.837 (0.782 / 0.957 / 0.853), set net 0.875 (0.830 / 0.959 / 0.913); pass groups
0.772 and 0.799; truth groups 0.886 and 0.915. Sizes are the same either way. See
docs/studies/MULTILOOK.md.*

- **Size**: the set net's length error is 40 % lower than the naive sum's, and it keeps falling
  with more looks (0.054 with one look, 0.032 with 16, on random subsets of big truth groups),
  where the naive sum stops at 0.048: it cannot tell which looks see the target end on.
  Both get better with a wider span of aspect (plots/multilook/learned_window_by_span.png).
- **Class**: 1 to 3 points better on the groups that the tracker makes, most on the ground. On
  random subsets of clean truth groups (learned_by_size.png) the naive sum is as good or a
  little better (0.882 against 0.854 with one look; 0.997 against 0.995 with 16): the set net
  wins where a group is not clean, with looks of other entities or false alarms in it.
- **False alarms in the group**: summing naively breaks (ships fall from 0.98 to 0.57 right,
  because the few maritime false alarms look like small boats), while the set net hardly moves.
- **Identity**: neither net knows an individual. Against negatives of the same class the ROC AUC
  is 0.51 to 0.52, for the embedding alone too (0.521). What the embedding learned is the class;
  its AUC of 0.835 against all negatives is the class mix. This agrees with the RCS study
  (MULTILOOK-RCS.md on its branch): within a class an entity keeps almost nothing of its own.
  One oddity not explained: the naive net's class agreement separates ships of one class at AUC
  0.78 (578 pairs); perhaps the layout of the class (one of six) shows in the posterior.

**Newest noise, not trained on** (n0.1s7: sea clutter, coasts, land, rain, discretes, wind
turbines): the noise heads are weak on the new kinds. ROC AUC of each kind against real looks,
window groups with one false alarm of n0.1s7 added per look (single / set): false_alarm 0.998 /
0.999, land clutter 0.918 / 0.963, rain 0.808 / 0.852, sea spikes 0.844 / 0.731, coast 0.721 /
0.751, discretes 0.817 / 0.685, wind turbines 0.676 / 0.693; all 0.909 / 0.897. With these false
alarms in every group, class right on window groups falls to 0.589 (single) and 0.781 (set).
The nets must be taught with the new noise before they are used with it.

**Taught with the newest noise** (in Go as "learned-noise" and "learned-single-noise"; the
nets of the table above stay "learned" and "learned-single"): the set net taught 2000
steps more on n0.1s3 (seed 3, ratio 0.1), and the single-look net taught afresh on it (4000
steps, fewer than the 10,000 of the first, so it is a weaker baseline than above), then tested on
n0.1s7 with one of its false alarms added per look to every window group:

| | single looks, summed | set net |
|---|---|---|
| noise ROC AUC, all kinds | 0.992 | 0.994 |
| by kind: sea spike / coast / land / rain / discrete / turbine | 0.983 / 0.998 / 0.998 / 0.987 / 0.962 / 0.796 | 0.990 / 0.998 / 0.998 / 0.992 / 0.965 / 0.843 |
| noise ROC AUC, the 352 false alarms that tracks took (window groups) | 0.990 | 0.995 |
| class right, window groups, with the false alarms added | 0.816 | 0.899 |
| the same without them | 0.851 | 0.904 |
| median length error, window groups, with them | 0.106 | 0.043 |

At ratio 0.1 the new kinds are easy once taught; wind turbines (50 of them) are the hardest.
Results: docs/fusion/results/multilook/learned/taught-n0.1s3/.

**Ratio 1** (a short check; not in Go): the set net of n0.1s3 taught 1000 steps more on n1s3,
tested on n1s7, where the tracks take 10,175 false alarms into window groups (one look in ten).
Noise ROC AUC of those tracked looks, by kind (single of n0.1s3 / set of n0.1s3 / set after
n1s3):

| kind (tracked) | looks | single, n0.1s3 | set, n0.1s3 | set, n1s3 |
|---|---|---|---|---|
| all | 10,175 | 0.977 | 0.988 | **0.997** |
| sea spike | 4,391 | 0.963 | 0.984 | 0.997 |
| coast clutter | 3,019 | 0.994 | 0.997 | 0.999 |
| boosted cell | 1,647 | 0.995 | 0.997 | 0.998 |
| rain | 457 | 0.977 | 0.993 | 0.999 |
| discretes | 406 | 0.913 | 0.919 | 0.979 |
| land clutter | 249 | 0.995 | 0.997 | 0.999 |
| wind turbine | 6 | 0.758 | 0.882 | 0.920 |

With one more false alarm added per look (67,273 in all) the set net of n1s3 gives 0.996 (wind
turbines 0.787 on 394). Class right on window groups stays 0.904 (0.897 with the added false
alarms), length error 0.041; the single-look net summed gives 0.848 (0.807). Ratio 10 was not
tried. Results: docs/fusion/results/multilook/learned/taught-n1s3/.

**Go**: the summaries and Same of Go agree with those of Python to 6e-6 (test sets of seed
7), and the nets with onnxruntime to 2.2e-6 (largest difference over the largest
value of each output) on 200 sets of seed 7 of 1 to 32 looks. It takes 1.7 ms for a set of 8
looks and 7.2 ms for 32 (about 0.2 ms a look, the CNN most of it) on one core of this shared
machine (load 18 at the time); the chip itself 12 µs. No cgo, weights embedded (545 kB and
201 kB).

## What is optimistic here

- Seeds 3 and 7 share the simulator's six layouts of scatterers of each class; the entities
  differ but the templates do not. Class and size are learned from the simulator's own model,
  so they are surely better here than on real radar.
- Today's false alarms are one boosted cell and trivial to see from one look (SNR alone gives
  an AUC of 0.99, as the RCS study found). The noise numbers on dev7 say little.
- The tracker keeps few false alarms, so the nets learned noise from false alarms that no track
  took, put into sets at random. The test with added false alarms follows the same recipe
  (as `fusion multilook -inject 1`).
- Groups of more than 32 looks (the nets were taught up to 32) are read whole; this was not
  looked at apart.

## The nets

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
