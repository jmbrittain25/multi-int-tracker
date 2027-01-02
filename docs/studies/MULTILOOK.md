# Many radar looks read together, in the fusion

*First version, 2 January 2027. Simulated data only. Everything was fitted or trained on seed 3
and measured on seed 7, which nothing was tuned on. Runs of 6 hours from 2027-01-04 07:00,
behind the MHT of this repository (best hypothesis only).*

Justin's question: the fusion has no latency limit. Can it read many HRR and RCS looks of one
candidate entity together, over a pass of a satellite or a window of time and from different
sides, and do better than one look at a time? For class, for size, for joining identities and
for throwing noise away, at false alarm rates from 10 % to ten times the true detections. And is
his doubt about RCS right?

## The answer in short

1. **Yes for class and size, when the looks are read by a learned set model.** On groups of
   seed 7 made by the tracker (one track over 30 minutes, median 8 looks), the set model gets
   the class right for 88 % of groups, against 63 % for the library read look by look (today's
   fusion) and 78 % for the simulator's own library. Its median length error is 4 %, against
   15 % and 9 %. A net of the same kind that reads one look at a time, summed over the looks,
   gets 84 % and 7 %: reading the set adds 4 points of class, halves the size error, and keeps
   the class when false alarms are in the track.
2. **The classic multi-look fit adds little.** Fitting true length and width across aspects, a
   back-projected image, an along-body layout and RCS compared at matched geometry gives 68 %
   of classes and 17 % length error: 5 points of class over the library, no better on length
   than one look with a typical width. The gain is from having many looks, not from the joint fit.
3. **Nothing tells two members of one class apart**, in one look or in many: every reader scores
   a ROC AUC of 0.50 to 0.51 against negatives of the same class. Justin's doubt about RCS holds:
   RCS tells classes, not individuals, even compared only at matched geometry (AUC 0.52). In this
   simulator members of a class differ only by one of six layouts and ±2 % size, so this says
   little about real ships.
4. **Noise: the set helps a net, not fixed rules.** At ten false alarms per true detection, four
   looks in five in the MHT's tracks are noise. The set net taught the new noise kinds flags them
   at ROC AUC 0.99 at every ratio; keeping 95 % of the real looks, it leaves 5 % of the noise,
   against 14 % for the same kind of net reading one look at a time and 60 % or more for the
   fixed rules. Class and size of the real entities hardly suffer (the set model 87 % right at
   ratio 1, 83 % at 10). But most of that noise should never reach the tracker: drop it on the
   hot path, and use the set in the fusion to catch what is left.
5. **In the fusion, end to end**, see below: the classic reader raises the class right (by
   detection) from 75 % to 89 % and cuts the length error from 15 % to 9 %, with identity F1
   unchanged (0.666 and 0.675).

![Class by reader](../fusion/plots/multilook/report-methods-class.png)

## Justin's doubt about RCS

Measured in [../fusion/MULTILOOK-RCS.md](../fusion/MULTILOOK-RCS.md), on seed 7:

- **RCS of one entity changes less with aspect than feared**, apart from flashes at broadside and
  nose: the median |ΔRCS| between two of its looks is 1.2 dB for ships, 2.0 dB for vehicles and
  1.6 dB for aircraft at the same aspect, and 1.7 to 3.2 dB at any aspect. Grazing matters as
  much as aspect, and another bandwidth adds about 0.7 dB. The satellite and the time between
  looks change nothing once the geometry matches.
- **But another entity of the same class, at the same geometry, differs by as much** (1.4 to
  2.6 dB). Another class differs by 4 to 8 dB. So RCS is evidence of class and size, not of the
  individual. Identity AUC against the same class: 0.51 at any geometry, 0.52 with aspect within
  5°, the same bandwidth and grazing within 5°; removing the class's mean RCS at that aspect
  does not help. An entity keeps no offset of its own (split-half r = 0.05 to 0.14).
- **Length from HRR is a size feature**: 8 % error per look for ships, 22 % for aircraft, 50 % for
  vehicles, while lengths within a class differ by only 3 to 5 %.
- **Matched geometry is common enough**: in 30 minutes an entity shows 4 to 5 sides 10° apart,
  mostly from different satellites; 52 % of pairs of track windows share a pair of looks within
  10° (81 % for ships).

What follows for the design: keep RCS as class and size evidence, with aspect and grazing in the
model (the library does this, and so do the nets); never compare RCS or profiles across
bandwidths; do not use RCS to join identities.

## What was built

| Part | Where | What it does |
|---|---|---|
| Looks as arrays | `fusion looks` (internal/fusion/lab/looks.go, npz.go) | every MTI detection of a recording with its profile, geometry, truth and the MHT track that took it, for Python |
| Groups and pairs | scripts/multilook/groups.py | the same groups for every reader: one true entity over 30 minutes, one track over one pass, one track over 30 minutes; pairs of track windows to join or keep apart |
| Shared types | internal/hrr/multi (look.go, registry.go) | Look, Summary, Extractor; readers register by name |
| Classic readers | internal/hrr/multi | length and width fit across aspects, back-projection, layout, RCS by geometry, profiles at matched geometry, noise against the rest of the set ([MULTILOOK-CLASSIC.md](../fusion/MULTILOOK-CLASSIC.md)) |
| Learned readers | scripts/multilook/learned_*.py, internal/hrr/setnet | a one-look net and a set net (a CNN for each look, two Transformer layers over the looks), as ONNX files and a pure-Go copy ([MULTILOOK-LEARNED.md](../fusion/MULTILOOK-LEARNED.md)) |
| The library as a reader | internal/fusion/libreader.go | the library look by look, summed as a piece of track sums them: the baseline |
| The harness | `fusion multilook`, scripts/multilook/score.py | any reader on the same groups, scored alike |
| In the fusion | internal/fusion/multilook.go, `-multilook` | class and size of pieces and entities, a join term, noise ([MULTILOOK.md](../fusion/MULTILOOK.md)) |
| RCS study | scripts/multilook/rcs_study.py | [MULTILOOK-RCS.md](../fusion/MULTILOOK-RCS.md) |

## Class and size, on the same groups

Seed 7 with today's noise (about 5 % false alarms, 45 of them in tracks), the window groups:
one track over 30 minutes, median 8 looks, 10,310 groups with a true entity. Class right is the
share whose likeliest class is the true one, with every class of the group's domain as likely as
the next; errors are medians of |estimate − truth| / truth. Every reader was run through
`fusion multilook` in Go and scored by score.py
([../fusion/results/multilook/report/](../fusion/results/multilook/report/)).

| Reader | Class right | ground | maritime | air | Length error | Width error |
|---|---|---|---|---|---|---|
| library (taught), look by look: today | 0.628 | 0.507 | 0.883 | 0.674 | 0.149 | 0.130 |
| the simulator's own library, look by look | 0.776 | 0.692 | 0.941 | 0.828 | 0.094 | 0.139 |
| one-look length, combined | 0.624 | 0.515 | 0.913 | 0.551 | 0.411 | 0.044 |
| one-look length with a typical width | 0.664 | 0.537 | 0.926 | 0.723 | 0.160 | 0.042 |
| classic multi-look fit | 0.683 | 0.552 | 0.936 | 0.773 | 0.165 | 0.053 |
| learned, look by look, summed | 0.837 | 0.782 | 0.957 | 0.853 | 0.070 | 0.030 |
| **learned set model** | **0.875** | **0.830** | **0.959** | **0.913** | **0.042** | **0.022** |

- With one satellite pass (pass groups, median 2 looks) every reader does worse: the set model
  0.799 and 5.1 % length error, the library 0.551 and 17.8 %. With the true entity over 30
  minutes (truth groups, no tracker errors): 0.915 and 3.8 %, the library 0.648 and 13.7 %.
- **What more looks bring**: the set model's length error falls from 10 % with one look to 3 %
  with 17 or more, and its class from 57 % to 96 %. The library goes from 39 % to 87 % and from
  31 % to 10 %. A wider span of aspect helps every reader in the same way (set model: 62 % right
  under 10°, 92 % over 90°).

![Length by number of looks](../fusion/plots/multilook/report-looks-length.png)
![Class by number of looks](../fusion/plots/multilook/report-looks-class.png)

- **Why the learned nets beat the simulator's own library**: the library keeps one mean and
  spread of RCS and one 48-bin shape for each class and side. The nets read the whole profile at
  three scales with its geometry, and the set model learns which looks see the target end on.
  Both were taught with labels from the simulator, as the simulator's library was built from its
  model, so compare them with that row rather than with the taught library. A real system
  learns from far fewer and noisier labels (self reports, imagery).
- The numbers in MULTILOOK-LEARNED.md are 2 to 6 points higher for class: there the nets'
  posterior kept the class mix of seed 3 as a prior. Here every reader has a flat prior, as the
  fusion has its own.

## Identity

Pairs of track windows, the second starting after the first ends and within two hours, near
enough to be one thing (121,403 pairs, 15,678 of them the same entity). ROC AUC:

| Reader | against all negatives | against negatives of the same class |
|---|---|---|
| library (taught) | 0.685 | 0.502 |
| the simulator's own library | 0.776 | 0.501 |
| one-look length, combined | 0.725 | 0.502 |
| classic multi-look fit | 0.757 | 0.497 |
| learned, look by look | 0.818 | 0.504 |
| learned set model | 0.835 | 0.513 |

All that any reader knows about identity is the class. The set model's embedding was trained to
tell individuals apart and learned only the class. Scored without balancing classes, a feature
can look useful purely from the class mix (RCS 0.57 and length 0.67 at 10° in a first pass of the
RCS study), so every identity score here is also given within a class.

## Noise, from 10 % to ten times

The new noise of the simulator (sea spikes, coast, land and rain clutter, clutter discretes,
wind turbines and the old boosted cells), seed 7, at 0.1, 1 and 10 false alarms for each true
detection. The true detections are the same at every ratio; the MHT tracks change. The ratio 10
run covers the first 3 hours only, as the whole 6 hours did not fit in memory beside the rest.

| False alarms per true detection | 0.1 | 1 | 10 (3 h) |
|---|---|---|---|
| noise looks that tracks took in (share of all noise) | 352 (3.5 %) | 10,175 (10 %) | 161,054 (33 %) |
| share of the looks in tracks that are noise | 0.4 % | 10 % | 79 % |
| 30-minute track windows: all / with a true entity | 10,455 / 10,365 | 15,362 / 10,477 | 74,788 / 5,550 |

Class right and median length error on the window groups that hold a true entity:

| Reader | 0.1 | 1 | 10 (3 h) |
|---|---|---|---|
| library (taught), look by look | 0.623 / 14.8 % | 0.614 / 15.0 % | 0.590 / 15.9 % |
| classic multi-look fit | 0.682 / 16.6 % | 0.673 / 17.0 % | 0.657 / 17.9 % |
| learned, look by look, taught the new noise | 0.800 / 8.9 % | 0.792 / 9.0 % | 0.757 / 9.3 % |
| learned set model, taught only the old noise | 0.872 / 4.2 % | 0.862 / 4.3 % | 0.824 / 4.6 % |
| learned set model, taught the new noise | 0.874 / 4.1 % | 0.868 / 4.1 % | 0.831 / 4.4 % |

Which looks in those tracks are noise: ROC AUC, and the share of the noise in tracks that is
left when the threshold keeps 95 % of the real looks in tracks:

| Reader | 0.1 | 1 | 10 (3 h) |
|---|---|---|---|
| classic rules, one look at a time | 0.937 / 41 % | 0.878 / 68 % | 0.877 / 69 % |
| classic rules, each look against its set | 0.925 / 28 % | 0.817 / 60 % | 0.814 / 63 % |
| learned, look by look, taught the new noise | 0.990 / 5.1 % | 0.977 / 14 % | 0.975 / 14 % |
| learned set model, taught only the old noise | 0.878 | 0.610 | 0.580 |
| learned set model, taught the new noise | 0.995 / 2.8 % | 0.988 / 4.7 % | 0.988 / 4.8 % |

The nets taught the new noise learned it at ratio 0.1 on seed 3 only; the one-look net had fewer
steps of teaching than the set net (MULTILOOK-LEARNED.md), so part of the gap between them may be
teaching rather than reading the set.

- **What the tracks take in.** The MHT keeps most noise out of its tracks at low ratios, but at
  ten false alarms per true detection it makes many tracks of clutter: a third of the noise ends
  in tracks and four looks in five in tracks are noise. This is why noise must be dropped on the
  hot path, before the tracker, as the hot-path thread does.
- **Class and size of the real entities hardly suffer.** From 0.1 to 1 every reader loses about
  a point of class; at 10 the set model loses 4 points and the library 3, and the length error
  stays. The set model taught only the old noise holds its class nearly as well as the one taught
  the new kinds; it just cannot say which looks are noise.
- **Which looks in a track are noise.** The set net taught the new kinds flags them at AUC 0.99
  at every ratio, and at a threshold that keeps 95 % of real looks it leaves 5 % of the noise in
  the tracks, a third of what the same kind of net leaves reading one look at a time (14 %).
  Taught a little more at ratio 1, the set net reaches AUC 0.997 (in Python only;
  MULTILOOK-LEARNED.md). Wind turbines are the hardest kind (0.79 to 0.92): they are real, fixed
  reflectors. Nets taught only the old noise fail on the new (0.58 at ratio 10). The classic
  rules judge each look against the rest of its set,
  which helps when a few false alarms are mixed into a real track (AUC 0.987 against 0.968 one
  look at a time, with one false alarm added per look on dev7), and harms when the whole track
  is clutter, as most of the noise in tracks is (0.81 against 0.88 at ratio 10).
- **With many false alarms mixed into real tracks** (added at random by `fusion multilook
  -inject`, a harder case than the tracker makes): the set net keeps ships at 97 % right where
  the one-look sum falls to 56 %, and with ten false alarms added per look the classic fit keeps
  55 % right against 40 % for one look at a time.

![Noise by ratio](../fusion/plots/multilook/report-noise-ratio.png)

## End to end, in the fusion behind the MHT

`fusion eval` on 6 hours of seed 7 behind the MHT, the reader's weights in the fusion fitted on
seed 3 with `fusion learn-multi` (docs/fusion/MULTILOOK.md has how it plugs in). "off" is the
fusion as it is today, with the library alone. Today's noise:

| | off (library) | classic | learned set model |
|---|---|---|---|
| weights fitted (class share, join weight, noise share) | | 1, 0.3, 0 | 0.9, 0.6, 0.1 |
| identity F1 | 0.666 | 0.675 | 0.662 |
| purity | 0.891 | 0.891 | 0.861 |
| IDs per entity | 2.78 | 2.69 | 2.70 |
| class right, by detections | 0.748 | **0.893** | 0.776 |
| mean log probability of the true class | -1.050 | **-0.364** | -0.674 |
| median length error | 15.2 % | **8.7 %** | 13.6 % |
| processor time reading sets, 6 h | | 445 s | 817 s |

At one false alarm per true detection (weights fitted at the same ratio on seed 3):

| | off | classic |
|---|---|---|
| identity F1 | 0.634 | 0.632 |
| purity | 0.900 | 0.887 |
| class right | 0.750 | 0.896 |
| median length error | 15.3 % | 8.3 % |
| noise flags on all detections: precision, recall | 0.991, 0.342 | 0.979, 0.344 |

- **The classic reader is the one to use in the fusion today**: it raises class right by 14
  points and cuts the length error almost in half, with or without noise, and leaves identity
  as it was. The fusion's entities pool the looks of all their pieces (up to 64 sets a round),
  which is where reading together pays.
- **The learned set model does worse end to end than on the groups.** Its join weight, fitted on
  seed 3 where the nets were also trained, was too high for seed 7 and cost 3 points of purity;
  and its class, far better than classic's on groups, gains less in the fusion. LEARNED-WHY
- **Noise in the fusion is the gate's job for now.** The gate was taught the old noise kinds
  and flags a third of the new noise; the MHT keeps 94 % of it out of its tracks at ratio 1.
  The noise weight of the classic reader fits to 0 (it made the truth less likely). The set net
  taught the new noise (above) was not run end to end.
TEN-X

## Running it where there is no internet

- The nets are trained in Python (PyTorch) and exported twice: as ONNX (opset 17, any number of
  looks), which the C++ side can load with onnxruntime, and as plain weight files that a pure-Go
  forward pass reads (no cgo), embedded in the fusion's binary. The Go copy agrees with
  onnxruntime to 2.2e-6 on 200 sets of 1 to 32 looks. Files: internal/hrr/setnet/models.
- Cost in Go, one core of this shared machine: about 0.2 ms a look for the set net (1.7 ms for
  8 looks, 7.2 ms for 32); in the fusion, about 11 s of processor time for each 5-minute round
  of 6 hours (see below). The classic reader takes about 6 s a round.
- Nothing calls out: the training data, the models and the code live in the repository and the
  Docker image. Training needs PyTorch; running needs nothing beyond the Go binary.

## Where the numbers are optimistic

- **The simulator is kind to size and class, and hard on identity.** Every class is one model
  with six layouts; the nets and the classic tables learned that model from labelled looks of
  seed 3, and seed 7 uses the same layouts. Real signatures vary more within a class (load,
  fittings, sea state), so class and size will be worse, and identity could be better.
- **Labels**: the learned nets, the classic tables and the simulator's library all learned from
  the simulator's truth. The taught library learned from what the fusion could label itself.
  That is the fairer comparison for a system in the field.
- **The tracker's aspect** is 0.6° off (median) for ships and aircraft and 5.8° for vehicles
  (90th percentile 34°). The readers use it, as the fusion would.
- **Noise**: in the recordings used here the chip position (ref_bin) gave the noise away (the
  noise thread fixed that after, in multi-int-sim feb1a19). None of these readers uses ref_bin;
  they centre the chip on its own power. The noise kinds were designed here, not measured.
- One seed for testing, 6 hours (3 at ratio 10). Differences below about 0.01 can be chance.

## What I advise

1. **Turn on `-multilook classic` in the fusion now.** It gave the biggest gain end to end (class
   right 75 % to 89 %, length error 15 % to 9 %) at no cost to identity, needs no training beyond
   tables fitted on labelled simulation, says why it decides as it does, and costs about 6 s of
   processor time a round. Fit its weights with `fusion learn-multi` on the data it will run on.
2. **Move to the learned set model for class and size** once it can be taught from labels that
   the real system has: self reports that agree with radar (ships), classified imagery. It reads
   the looks far better than any fixed rule, but only as well as its labels. Fit its weights in
   the fusion on data that it was not trained on, and keep its join weight at 0 (it knows only
   the class, which the fusion already uses, and over-weighted it cost 3 points of purity).
3. **Do not join identities on RCS or HRR** within a class. Use them to keep apart tracks of
   different classes and sizes, which they do well, and let time, place and motion join the rest.
4. **Reject noise on the hot path, one look at a time** (the hot-path thread's gate), and teach
   it the noise kinds it will meet. In the fusion, the set net then catches most of what the
   gate and the tracker let through (it leaves a third of what a one-look net leaves) and
   revises the flags late. Tracks made wholly of clutter need a
   judgement of the whole track, which no reader here makes yet: a head of the set net that says
   whether a track is real is the natural next step.
5. **Before trusting any identity result, give the simulator real spread within a class**
   (loads, fittings, hull differences, sea state), and check the readers against real HRR of
   ships labelled by their self reports.

## How to run

```sh
fusion looks -i test.gob.zst -o test.npz                          # looks, truth, MHT tracks
python3 scripts/multilook/groups.py test.npz test-groups.npz      # groups and pairs
fusion multilook -looks test.npz -groups test-groups.npz -x learned -o learned.npz
python3 scripts/multilook/score.py test.npz test-groups.npz out library=lib.npz learned=learned.npz
python3 scripts/multilook/report_plots.py plots out/score.json
python3 scripts/multilook/report_plots.py --noise plots 0.1=a/score.json 1=b/score.json 10=c/score.json
fusion eval -i test.gob.zst -hours 6 -brief -tracker-kind mht -multilook classic -learned learned-classic.json
```

Readers: library, library-simulator, single, single_shares, classic, learned-single, learned,
learned-single-noise, learned-noise, stub (`fusion multilook -h`).
