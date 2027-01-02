# Many looks read together, in the fusion

The fusion can hand the radar looks of each piece of a track, and of each entity, to a
reader of many looks (`internal/hrr/multi`): an extractor that sees a set of HRR profiles
from different sides at once, rather than one at a time. It is off by default.

    fusion eval ... -multilook stub          # or FUSION_MULTILOOK=stub; off for none
    fusion run  ... -multilook stub
    fusion learn-multi -i dev3.gob.zst -hours 6 -multilook stub -o learned-stub.json
    fusion eval ... -multilook stub -learned learned-stub.json

Extractors register themselves by name (`multi.Register`, in an `init` of their package);
`cmd/fusion/multiflags.go` imports them. `stub` (`internal/hrr/multi/multitest`) reads only
the extent of the strong bins of each look: the floor that real extractors must beat.

## Where it plugs in

| | What the reader says | Where it goes | Counted once because |
|---|---|---|---|
| Class and size | `ClassLL`, `Length`, `Width` | the class and size evidence of the piece (`Piece.Looks`) | the library reads the same profiles, so the two are **mixed**: a share `class` from the set, the rest from the library |
| ... of an entity | the same, of the kept looks of all its pieces | the entity's evidence (`Graph.Evidence`), in place of its pieces' own readings | it replaces, not adds |
| Joins | `Same` of two summaries | a term of its own in `worth()` (graph.go), for each join of a chain, limited to ±12 like other features, times the weight `same` | a term of its own |
| Noise | `NoiseProb` of each look | the log odds of a false alarm, mixed with the gate's by the share `noise`; above 0.95 the look leaves the evidence of its piece; the flags are revised | mixed, not added |

- **Class and size.** `ClassLL` gives the class; `Length` and `Width` then say which size
  within the class, normalised so that the class likelihood stays what `ClassLL` says (the
  size is not counted twice if `ClassLL` holds it). Without `ClassLL` the size alone says
  what it can of the class. The mix is convex: whatever the share, each look counts once.
- **Entities.** Each piece keeps up to 6 looks, the clearest of each sixth of the folded
  aspect and none likelier noise than not, when its profiles go (about 2 kB a look). After
  each round the kept looks of all pieces of each entity that changed (at most 64) are read
  together. That reading stands in place of its pieces' own in what the fusion says of the
  entity (class, length, settings by class); the sampler still weighs pieces, because an
  entity's reading changes with every move it tries.
- **Joins.** Each piece with a set is held against the last one before it in the chain
  that has one. `Same` only compares summaries made already, and its answer is remembered
  for each pair of sets, so the sampler, which asks for it very often, costs little more.
  The weight `same` is 0 (off) unless it was fitted or given.
- **Noise.** The gate judges each look alone; the set judges it with the others of its
  piece. A revised verdict (`revised: true`, flag `looks_together`) is written with the
  flags of the minute when the probability moved by 0.05 or crossed one half.

## Weights

`Learned.Multi` holds, for each extractor, `class`, `same` and `noise`; an extractor with
none gets `class` 0.5, `same` 0 and `noise` 0.5. `fusion learn-multi` fits them on one
recording (seed 3 in the reports, never the test seed), each on its own:

- `class`: the share that gives labelled pieces the best mean log probability of their true
  class;
- `same`: the weight that best picks the true predecessor of each labelled node among those
  that the graph offers, the other weights as learned (as `fusion learn` does for them);
- `noise`: the share that gives the hits in pieces the best mean log probability of the truth.

`-multilook-class`, `-multilook-same` and `-multilook-noise` set them by hand. The name of
the extractor joins the sum of learned numbers in `fusion.json` (only when one is used, so
the sum of runs without one does not change), and its weights are part of the learned
numbers, so a restart with another extractor asks for another `-out`, as for another library.

## Results on dev7 (seed 7, test), 6 h behind the MHT

Today's noise (about 5 % false alarms). Weights fitted on dev3 (seed 3) with `fusion
learn-multi`; the classic and learned extractors were also calibrated or trained on seed 3
by their own agents. `fusion eval -i dev7.gob.zst -hours 6 -brief -tracker-kind mht
-multilook <x> -learned learned-<x>.json`, GOMAXPROCS=2, on a machine shared with other
jobs (load 10 to 25), so wall times compare poorly.

| | off (library) | stub | classic | learned, old nets | learned, new nets | learned-noise |
|---|---|---|---|---|---|---|---|---|
| weights (class, same, noise) | | 0.1, 0, 0 | 1, 0.3, 0 | 0.9, 0.6, 0.1 | 1, 0, 0 (by hand) | 1, 0, 0 (by hand) |
| identity F1 | 0.666 | 0.670 | 0.675 | 0.662 | 0.686 | 0.682 |
| purity | 0.891 | 0.896 | 0.891 | 0.861 | 0.894 | 0.894 |
| IDs per entity | 2.78 | 2.77 | 2.69 | 2.70 | 2.62 | 2.60 |
| class right (by detections) | 0.748 | 0.806 | 0.893 | 0.776 | 0.923 | 0.928 |
| mean log probability of the true class | -1.050 | -0.938 | -0.364 | -0.674 | -0.360 | -0.320 |
| median length error | 15.2 % | 12.9 % | 8.7 % | 13.6 % | 4.5 % | 4.4 % |
| noise flags, all detections: precision, recall | 0.948, 0.953 | the same | the same | 0.952, 0.953 | the same as off | the same as off |
| time reading sets, summed over processors | | 3 s * | 445 s | 817 s | 337 s | 264 s |

\* before the power of looks was kept per hit; 14 s after, with the join term on.

![dev7: class right, length error and identity F1 by reader](plots/multilook/dev7-fusion.png)

"Old nets" are those of 695508f (in 2581a75), before 5267e62 put in the trained and
calibrated ones; "new nets" are those of 5267e62 (`learned` in e99bf4e) and `learned-noise`
(f03dd2a, taught on the newest noise). The weights of the new nets were set by hand (class
from the set only, no join term, no noise), not fitted: there was no time for `fusion
learn-multi` on dev3 with them. It is one run on seed 7 each and nothing was tuned on it,
but the nets were trained on the simulator's seed 3 and the simulator and the nets share
the model of the returns, so these numbers are likely better than real data would give.

### Why the learned nets' 0.903 on window groups was 0.776 end to end

The end-to-end runs above used the old nets; the 0.903 is of the new ones. Through the same
harness (`fusion multilook` on dev7's window groups, `scripts/multilook/score.py`), the old
nets get class right 0.499 on window groups (truth groups 0.530, passes 0.448), flat with
the number of looks (0.42 at one look, 0.48 at 17 or more): they had not learned the
class. The new nets, through the same harness and build, get 0.875 (0.960 at 9 to 16
looks; the 0.903 kept the class mix of seed 3 as a prior, see docs/studies/MULTILOOK.md). End to end, with the new nets
and the class from the set alone, class right is 0.923.

So the old nets' 0.776 came from the library and from pooling the pieces of an entity, not
from the set: with the join term off it is 0.777 (share 0.9) and 0.785 (share 1). The
fusion's prior is not the cause: on dev7's pieces with the old nets (`fusion learn-multi`,
pieces only, as a check; no weight taken from it) the mean log probability of the true
class is -1.338 from the library alone, -1.047 at share 0.9 and -1.064 at share 1; at
share 1 the likeliest class is right for 0.651 of the pieces while its probability is 0.559
on average, so the reading is if anything too unsure, and halving the set's evidence makes
it worse (-1.216). Wrong class readings also cost purity without any join term (0.874 at
share 0.9, 0.865 at share 1, against 0.891 off), probably because pieces of one entity that
read as different classes are kept apart and pieces of different entities that read alike
are joined (not checked piece by piece). The join weight 0.6 cost a little more (0.861).
Weights of a trained extractor should be fitted on data that it was not trained on, and its
harness numbers checked against the build that the fusion runs.

On this data only 17 of 92,253 detections in pieces are false alarms: the MHT leaves almost
all of today's noise out of its tracks, so the noise weights cannot be fitted here and stay
at 0; the flags are the gate's. The stub with join weight 1 instead of the fitted 0 loses
F1 (0.658), and with shares 0.5 instead of the fitted ones it loses F1 (0.650) and flags
twice as many real detections: the fit matters.

Cost of the join term (stub, weight 1): 126 million terms asked in 72 rounds, 1.7 million a
round; 96.6 % were known already, 4 million calls of Same in all.

## At one false alarm for each true detection (n1s7, the newest noise)

Weights fitted on n1s3 (the same rate, seed 3). There the classic `NoiseProb` made the
truth less likely at every share, so its share is 0; what is fitted is a scale (0.4) and a
bias (+0.55) that set right the gate, which was taught the old kinds of noise and is often
sure and wrong on the new ones. The classic extractor was calibrated on dev3, also with the
old noise.

| | off | classic |
|---|---|---|
| identity F1 | 0.634 | 0.632 |
| purity | 0.900 | 0.887 |
| class right | 0.750 | 0.896 |
| median length error | 15.3 % | 8.3 % |
| false alarms among detections in pieces | 6,596 of 97,955 | the same |
| flags in pieces: precision, recall | 0.760, 0.090 | 0.585, 0.130 |
| flags on all detections: precision, recall | 0.991, 0.342 | 0.979, 0.344 |

- The MHT keeps 94 % of the false alarms out of its tracks; of all of them the gate
  flags only a third (recall 0.34). The gate should be taught the new noise first
  (`fusion learn -gate-only` on n1s3); reading looks together adds nothing to it yet.
- Class and length gain as much as on dev7: the noise in the pieces does not hurt them.
- In that run hits of long pieces beyond the 128 that are read kept the gate's own scale
  (fixed since, 68911cd), so the flags in pieces mixed two scales.

## At ten false alarms for each true detection (n10s7, the newest noise)

`fusion eval -i n10s7.gob.zst -hours 3` (and `-hours 1`) `-brief -tracker-kind mht`,
one run at a time. Classic with the weights fitted on n1s3 (no fit at this rate on seed 3
was ready); learned-noise first with weights set by hand (class 1, same 0, noise share 0.5,
no scale or bias), then fitted with `fusion learn-multi -i n1s3.gob.zst -hours 3
-multilook learned-noise` (class 1, same 0.8, noise 0.9, scale 0.88, bias 0.42; the log
score of the truth of hits in pieces goes from -0.170, the gate set right, to -0.068), and
the same with the join term off.

| | off, 3 h | off, 1 h | classic, 1 h | learned-noise, 1 h | learned-noise fitted, 1 h | the same, join off |
|---|---|---|---|---|---|---|
| identity F1 (precision, recall) | 0.305 (0.200, 0.646) | 0.472 (0.355, 0.705) | 0.478 (0.359, 0.714) | 0.486 (0.365, 0.726) | 0.493 (0.371, 0.736) | 0.486 (0.365, 0.726) |
| purity | 0.938 | 0.947 | 0.945 | 0.944 | 0.937 | 0.944 |
| IDs per entity | 2.00 | 1.31 | 1.29 | 1.24 | 1.19 | 1.24 |
| class right | 0.756 | 0.753 | 0.857 | 0.916 | 0.915 | 0.916 |
| median length error | 14.1 % | 11.5 % | 6.3 % | 4.1 % | 4.2 % | 4.1 % |
| false alarms, real detections | 495,631, 51,042 | 164,582, 16,759 | the same | the same | the same | the same |
| in pieces | 117,515, 43,693 | 18,716, 13,891 | the same | the same | the same | the same |
| flags in pieces: precision, recall, AUC | 0.992, 0.096, 0.785 | 0.988, 0.094, 0.816 | 0.974, 0.140, 0.724 * | 0.997, 0.269, 0.974 | 0.992, 0.638, 0.987 | the same |
| flags on all detections: precision, recall, AUC | 0.999, 0.338, 0.745 | 0.999, 0.342, 0.710 | 0.998, 0.347, 0.577 * | 0.999, 0.362, 0.723 | 0.998, 0.404, 0.669 * | the same |
| time reading sets | | | 4.8 s | 12.4 s | 18.1 s | 14.8 s |
| wall time, peak memory | 2,535 s, 5.8 GB | 356 s, 1.3 GB | 341 s, 1.5 GB | 321 s | 325 s | 312 s |

\* With a share of 0 the fused flag is the gate's set right by a scale and bias, which
should rank as the gate does. It ranks worse, probably because the gate's probability is
held within 1e-4 of certainty first, so the many values of the gate that are surer than
that tie (not checked hit by hit). It is not the hits that no set read: fe1ca77 put them
on the same scale and the run gives the same numbers. On all detections the AUC also mixes
two scales, since the fusion does not judge hits outside pieces.

- The numbers are sensible, and say where the trouble is. At this rate the MHT lets a
  quarter of the false alarms into its tracks (117,515 of 495,631 in 3 h: 73 % of what is in
  pieces), against 7 % at ratio 1. Identity precision falls to 0.20 because those count
  against the IDs they are in; purity of the real entities stays at 0.94, and class and
  length of the real entities are as good as at lower rates.
- The gate, taught the old noise, flags a third of all false alarms and a tenth of those
  in pieces. learned-noise, reading the looks of a piece together, ranks the hits of
  pieces far better (AUC 0.974 by hand, 0.987 fitted, against 0.816). Fitted on n1s3 it
  flags 64 % of the false alarms in pieces at precision 0.992, against the gate's 9 %. Its
  nets were taught on noise at ratio 1 (e99bf4e), and the simulator and the nets share the
  model of the returns: optimistic. The fitted join weight (0.8, fitted on seed 3) trades
  purity (0.944 to 0.937) for fewer IDs (1.24 to 1.19) and F1 (0.486 to 0.493).
- The fusion only takes a very likely false alarm out of the class evidence of its piece;
  it stays in the piece, so identity precision gains little (0.355 to at most 0.371). Taking such hits out of the
  pieces (or out of the tracker, on the hot path) is the next step.
- Time and memory are not linear in the hours: 356 s and 1.3 GB for the first hour, 2,535 s
  and 5.8 GB for three, as tracks of noise pile up (a round looks at 1,438 pieces in the
  first hour and 4,517 in the second, against about 600 at lower rates). The 3 h run
  said its first hour after 1,426 s, most of it the MHT (1,672 s for the MHT alone in the
  lead's `fusion looks` of the same data); at ratio 1 the MHT takes 31 to 42 s for an hour
  of data, at today's noise 10 to 14 s.

## Cost

Measured on a machine shared with other jobs (load 10 to 25), GOMAXPROCS=2, so only the
time spent inside the reading of sets is exact; wall times are not comparable between runs.

| | sets of pieces | sets of entities | time reading sets, 6 h | per round (72) |
|---|---|---|---|---|---|---|
| stub | 35,200 of 26.8 looks | 25,379 | 14 s | 0.2 s |
| classic | 35,200 | 25,588 | 445 s | 6.2 s |
| learned, old nets | 35,200 | 26,044 | 817 s | 11.3 s |
| learned, new nets | 35,200 | 25,142 | 337 s | 4.7 s |
| learned-noise | 35,200 | 25,137 | 264 s | 3.7 s |

Summed over processors. The join term: about 1.7 million terms a round, 97 % already known,
4 to 5 million calls of `Same` in 6 hours. The stub's `Same` takes about 50 ns and its
`Summarize` 31 µs for 26 looks (BenchmarkSame, BenchmarkSummarize); those of the others
were not timed alone. Memory: about 0.5 GB more than off at 2.1 GB (the kept looks and the power of the
looks of open pieces).

The MHT itself took 51 to 84 s for 6 h of dev3 and 184 to 252 s for 6 h of n1s3: three
times as long at ratio 1, under the same kind of load.
