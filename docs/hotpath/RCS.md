# RCS, length and shape on the hot path: a harsher trade study

*Simulated data. Measurements of looks: the test run (seed 7, 12 hours), with every ratio
learned on the base run (seed 3) and judged on the test run. Tracking: the test run behind the
MHT of this repository, first 6 hours for the results and hours 6 to 12 to see what is chance,
library `taught`. Nothing was tuned on the test run.*

## The answer to Justin, in short

__RESULTS_SHORT__

## What was measured

For every detection of one entity, the truth gives the entity's heading, so the side that the
radar saw (aspect, 0 at the bow, 0 to 360 with the side) and the grazing angle are known. Pairs of
looks were then compared (`docs/hotpath/rcs_pairs.py` on the output of `fusion rcs`):

- **same**: two looks of one entity at most 3 hours apart (9.7 million pairs on test);
- **near**: looks of two entities within 5 km and 10 minutes of each other (628,000 pairs), the
  pairs that a tracker actually has to tell apart;
- **classes**: two entities of different classes of one kind, seen at a similar geometry.

### RCS: how much two looks of the same entity differ

Standard deviation of the difference of RCS between two looks, dB (test run, the simulator's RCS):

| | change of side 0–2° | 2–5° | 5–10° | 10–20° | 20–45° | 45–90° | >90° | two **near** entities | two **classes** |
|---|---|---|---|---|---|---|---|---|---|
| ships (maritime) | 2.2 | 2.5 | 2.8 | 3.0 | 3.3 | 3.5 | 3.5 | 13.5 | 17.0 |
| vehicles (ground) | 4.3 | 4.7 | 5.1 | 5.4 | 5.6 | 5.6 | 5.7 | 7.8 | 6.7 |
| aircraft | 4.5 | 4.8 | 4.8 | 5.1 | 5.5 | 5.7 | 5.5 | 10.1 | 7.2 |

| | change of grazing 0–1° | 1–3° | 3–6° | 6–12° | >12° | within 1 min | 1–5 min | 5 min–3 h | same satellite | another satellite |
|---|---|---|---|---|---|---|---|---|---|---|
| ships | 2.9 | 3.0 | 3.2 | 3.5 | 4.2 | 2.4 | 3.7 | 3.3–3.5 | 3.1 | 3.3 |
| vehicles | 5.3 | 5.4 | 5.4 | 5.5 | 5.7 | 4.5 | 5.6 | 5.6 | 5.3 | 5.6 |
| aircraft | 4.8 | 4.9 | 5.0 | 5.3 | 5.9 | 4.7 | 5.3 | 5.4–5.7 | 5.1 | 5.5 |

![RCS difference against the change of geometry](plots/rcs-spread.png)

- **Justin is right about the direction.** The difference grows with every change of geometry:
  for ships from 2.2 dB within 2° of side to 3.5 dB beyond 45°, and from 2.9 to 4.2 dB with the
  grazing angle; a look within a minute of another (same pass, same satellite) differs by 2.4 dB,
  a few minutes later by 3.7 dB. Another satellite adds little by itself (3.1 against 3.3 dB):
  in this simulator it matters through the other geometry it brings, not through calibration.
- **In this simulator the effect is small against what tells entities apart.** Two ships near
  each other differ by 13.5 dB, because they are mostly of different classes (20 to 48 dBsm). For
  vehicles it is the other way round: two vehicles near each other differ by 7.8 dB, hardly more
  than two looks of one vehicle (5.6 dB). Vehicles near each other are mostly of one class, and
  **RCS tells classes apart, not members of one class**: the mean RCS of two entities of one class
  differs by 0.4 dB (ships) to 0.8 dB (aircraft), against 2.4 to 4.3 dB from look to look.

### What a comparison is worth

A ratio of the likelihood of the difference for the same entity against two near entities was
learned on the base run, one for all geometries (as a tracker that does not know the geometry
would have to use), and applied to the pairs of the test run at most 30 minutes apart. Mean ratio
(natural log) for same and near pairs, how well it separates them (AUC, 0.5 is chance), and the
share of same pairs that it scores against (negative), in all and by geometry (similar: side
within 5° and grazing within 3°; near: within 20° and 6°):

| feature | kind | mean, same | mean, near | AUC | against the same entity: all | similar | near | different geometry |
|---|---|---|---|---|---|---|---|---|
| RCS | ships | +0.46 | −1.73 | 0.75 | 13 % | 4 % | 7 % | 16 % |
| RCS | vehicles | +0.04 | −0.10 | 0.56 | 27 % | 16 % | 20 % | 28 % |
| RCS | aircraft | +0.25 | −0.31 | 0.69 | 27 % | 22 % | 21 % | 27 % |
| length, `look()` | ships | +0.48 | −0.75 | 0.77 | 14 % | 5 % | 6 % | 16 % |
| length, `internal/hrr` | ships | +0.71 | −0.79 | 0.82 | 27 % | 15 % | 16 % | 30 % |
| length, `look()` | vehicles | +0.03 | −0.04 | 0.58 | 44 % | 35 % | 40 % | 45 % |
| length, `internal/hrr` | aircraft | +0.52 | −0.56 | 0.78 | 29 % | 25 % | 23 % | 29 % |
| top share (shape) | ships | +0.30 | −0.41 | 0.70 | 26 % | 17 % | 20 % | 28 % |

![Share of same-entity pairs scored against, by geometry](plots/rcs-evidence.png)

- **A geometry-blind RCS comparison speaks against the same ship 4 times as often when the
  geometry changed** (16 % against 4 %). This is Justin's point, measured.
- **The length is as aspect dependent as RCS, once corrected for the aspect it is not**: the
  extent along the line of sight of a ship differs by 0.4 (log) within 2° of side and by 1.0 beyond
  45°; the length from it with the true aspect differs by 0.5 and 0.7.
- **For vehicles nothing of one look tells near vehicles apart**: all features have AUC 0.52 to
  0.58. Cars are near cars.
- A ratio that knows the geometry (one for each geometry bin) separates a little better where
  the geometry is similar (ships, RCS: AUC 0.78 within 20°, against 0.74 beyond) but is not the
  large gain one might hope: in this simulator RCS changes slowly with aspect.

### Is the simulator's RCS too kind?

Yes, for the look-to-look spread at a fixed geometry, and for flashes.

- **Published X-band measurements** of vehicles: the RCS of a car changed by more than 10 dB within
  0.35° of aspect, with a standard deviation of 7.1 dB over aspect; large vehicles show flashes at
  the cardinal aspects 10 to 20 dB above their oblique mean; Swerling 1 (an exponential power, 5.6
  dB of standard deviation in dB) fits look-to-look statistics best (Raynal et al., Sandia, 2011,
  [SAND2011-2782C](https://www.osti.gov/servlets/purl/1140880), which also cites Palubinskas and
  Runge for the car). A small boat measured from the shore fluctuates with a coefficient of
  variation near 1 at every aspect, again Swerling 1 (Xia et al., *Electronics* 11(16), 2022,
  [doi page](https://www.mdpi.com/2079-9292/11/16/2573/htm)). Ship RCS charts vary by tens of dB
  over azimuth, with percentiles plotted in 2° steps (Skolnik and Shaddix, NRL Memorandum Report
  2548, 1973, [AD-754408](https://apps.dtic.mil/sti/pdfs/AD0754408.pdf)).
- **The simulator** gives the same ship within 2° of side and 1° of grazing a difference of 2.2 dB
  (1.6 dB for one look), the same vehicle 4.3 dB (3.0 dB for one look). Its big ships are only 2 to
  6 dB brighter broadside than from other sides; within a class and a sector of aspect their RCS
  varies by 1.3 to 1.6 dB.
- **Part of that steadiness is right**: the simulator reports the RCS as the power of the whole
  profile, a band average over 150 to 600 MHz. The return of a target of radial length L decorrelates
  over about 150 MHz / L (Nathanson and Reilly, APL Technical Digest, 1970,
  [pdf](https://secwww.jhuapl.edu/techdigest/Content/techdigest/pdf/APL-V09-N06/APL-09-06-Nathanson.pdf)),
  so a 150 MHz band averages about L independent samples for a ship of L metres, and the
  fluctuation falls accordingly. A real radar that reports the power of the whole profile would
  see a steadier RCS than the narrowband numbers above.
- **What the simulator lacks**: flashes as strong as measured ones, calibration that differs from
  satellite to satellite (it draws 0.7 dB for each dwell and 0.5 dB for each detection, nothing
  that stays with a satellite), multipath over the sea at low grazing angles (most ship looks
  are at 6° to 12°), and radars that report a narrowband RCS.

So the study adds a harsher RCS, in the lab only (`hotstate.Harsh`, `fusion eval -rcs-harsh
harsh`): for each entity a random smooth function of side and grazing with 4 dB of standard
deviation and a correlation of 3° of side and 5° of grazing, for each satellite a fixed offset of
2 dB, and for each look a Swerling 3/4 fluctuation (4 degrees of freedom, 3.5 dB). It scales the
target's echo above noise in the profile by the same dB as the RCS, so RCS and profile stay
consistent; the calibration offset moves the whole profile with its noise. `mild` is half of that
(2 dB, 5°, 1 dB, 8 degrees of freedom). With `harsh`, two looks of one ship differ by 6.4 dB within
2° of side and 9.0 dB beyond 20°, vehicles by 8.3 and 10 dB: in line with the measurements above.

__HARSH_EVIDENCE__

## The ways

All are feature states of the track (`feedtracker.FeatureState`, with `Clone` for the branches of
the MHT and `MarshalBinary` for a handoff), in `internal/hotstate`, and none needs a library.

| way | what is compared | state of a track | handoff |
|---|---|---|---|
| `none` | nothing | | 0 |
| `rcs-off` | length from the spread of the profile (as `fusion.Attributes` reads it), no RCS | log length and its variance | 11 bytes |
| `rcs-on` | that length and one RCS level for all geometries: `fusion.Attributes`, the reference | RCS level, log length, variances | 21 bytes |
| `rcs-gated` | that length, and RCS only against looks of a similar geometry | length, and a table of RCS by sector of side and band of grazing | 11 + 7 + 11 a cell (at most 8) |
| `length` | length from the HRR extent of `internal/hrr`, as a belief over 40 lengths, averaged over the aspects the course allows | 40 bytes of belief | 43 bytes |
| `length-shape` | that, and four numbers of the shape of the profile (share of energy near the strongest point, kurtosis, entropy, symmetry) | belief, and a level and spread for each number | 63 bytes |
| `length-gated` | `length` and the gated RCS | both | 43 + table |
| `learned` | the embedding (16 numbers) and the 26 class probabilities of the chip network of `internal/hrr/nn`, against the mean of the track's | mean direction of the embeddings, mean class probabilities | 45 bytes |

**`rcs-gated`, how it works.** Each track keeps a small table of cells: one for each sector of 15°
of the side it is seen from (0 to 360°, as port and starboard differ) and each of three bands of
grazing angle (below 15°, 15 to 35°, above 35°). A cell holds the RCS level of its looks in dB
with its variance, the mean side and grazing of those looks, the time of the last one and its
satellite; at most 8 cells, the one seen longest ago goes first. A new look is compared only with
the cell that predicts it best among those within 20° of side and 8° of grazing. The variance of
that prediction is V = P + R + A·|Δside| + G·|Δgrazing| + Q·Δt + S·[other satellite], with R, A,
G, Q and S for each search mode fitted on the base run (for ships with the simulator's RCS: R =
2.3 dB², A = 0.15 dB² a degree, G = 0.61 dB² a degree, S = 0.6 dB²; with harsh RCS R = 19 dB², A =
0.85, G = 0.96, S = 22). Without such a cell RCS says nothing: it cannot speak against the track.
The side needs the course; looks taken before the track has a course good to 25° wait (at most
two, with the bearing they were seen from) and are placed when it has one. With perfect tracks,
an earlier look within 20° and 8° exists for 90 % of ship looks, 77 % of vehicle looks and 71 % of
aircraft looks over 6 hours (from another satellite in about half of them), so gating keeps most
comparisons.

**`length`, how it works.** The extent of a look is a measurement of the length through the box
model of `internal/hrr` (agent extract): on average Seen(SNR)·Facing(a)·G(a, g)·L, with G = (|cos
a| + W|sin a|) cos g + H sin g and a spread that grows with the length. With a course known to
30°, the likelihood of the extent for each length is averaged over five aspects around the one
the course gives (Gauss-Hermite); without one, over all aspects. So a new track's first look seen
end on already says the length, and one seen broadside says only that the length is at least the
width it shows. Taking a look multiplies the belief by the likelihood and mixes back 2 % of what
the search mode sees, so that no length is ruled out for good. A look is compared as the ratio of
its likelihood under the track's belief to that under anything of the search mode.

**`learned`.** The network (agent learn) reads the chip once for each detection, about 250 µs in
Go. Its ratio is a·cosine + b·log(Σ q·p/π) + c, fitted on the base run for each search mode by a
logistic regression of each look against its own entity's earlier looks and against near
entities' looks, with even weights. On the base run that separates the same entity from a near
one with AUC 0.83 (ships), 0.70 (vehicles) and 0.93 (aircraft), but the network was trained on
the base run too, so those are optimistic; the tracking results below are on the test run. The
network reads the RCS beside the profile, so harsh RCS reaches it too.

## What they bring

__RESULTS__

## Doppler, heading and length

- **Range rate is already used.** It is a row of the kinematic filter's observation
  (`internal/feedtracker/tracker.go`, `fromDetection`: the speed along the line of sight with the
  radar's sigma and 0.3 m/s for sway). It gives the velocity along the line of sight only; the
  heading comes from several looks.
- **One look's extent, with a known length, gives the aspect**, folded to 0–90° (four-fold: a,
  180 − a, and the mirror on the other side). **The sign of the range rate says whether the target
  comes nearer or goes away**, right for 98 % of vehicle looks and all ship looks above 1 m/s, which
  leaves two headings, one either side of the line of sight. With the speed along the line of
  sight, the speed follows: |range rate| / (|cos a| cos g). Measured on the test run with the true
  length (`docs/hotpath/rcs_heading.py`, box model of `internal/hrr`):

  | | folded aspect, median error | heading (nearer of two), median error | within 20° | speed, median error |
  |---|---|---|---|---|
  | ships, length known | 5.7° | 5.7° | 81 % | 9 % |
  | ships, length known to 15 % | 9.5° | 9.5° | 73 % | 16 % |
  | ships, length known to 30 % | 13.7° | 13.7° | 63 % | 24 % |
  | vehicles, length known | 16.7° | 16.9° | 55 % | 59 % |
  | aircraft, length known | 33° | 33° | 35 % | 56 % |

  ![Heading from one look](plots/rcs-heading.png)

  For ships this is useful: a new track of a ship whose length is known (from earlier looks, or
  from the fusion) has a heading to within about 10° and its speed from its first look, up to the
  left-or-right ambiguity that a second look settles. For vehicles it works near broadside (93 %
  within 20° between 75° and 90°) and fails end on; for aircraft, whose span is about their length,
  not at all. It is not built into a way here; a C++ tracker could use it to start a track with
  the two headings as two hypotheses.
- **No micro-Doppler from these profiles.** The HRR profiles of the MTI files hold power by range
  only, averaged over the coherent intervals of the dwell: there is no Doppler for each range bin,
  so wheels, tracks, rotors and propellers cannot be seen. That needs a range-Doppler chip: range
  bins by Doppler bins of one coherent interval, or the complex samples to make one. The HRR
  segment of STANAG 4607 has, as I read the format, room for this: Doppler resolution and bin
  spacing beside those of range, a Doppler index for each sample, and magnitude or complex
  samples. Whether Justin's radars fill it is the question to ask before any micro-Doppler
  feature; check against the edition of 4607 that his feeds use. The simulator writes magnitude by
  range only.

## Recommendation for the hot path

__RECOMMENDATION__

## What a C++ developer would build

__CPP__

## How to run it

```sh
fusion rcs -i s7-12h.gob.zst -o looks-s7.csv.gz [-harsh harsh] [-learned]   # every look with its truth
python3 docs/hotpath/rcs_pairs.py -train looks-s3.csv.gz -test looks-s7.csv.gz -o pairs-normal.json
python3 docs/hotpath/rcs_heading.py looks-s7.csv.gz internal/hrr/models/length.json heading-s7.json
fusion eval -i s7-12h.gob.zst -hours 6 -brief -tracker-kind mht -library taught -hot rcs-gated -rcs-harsh harsh -o x.json
fusion eval ... -hours 12 -from 6 ...                                          # the second window
python3 docs/hotpath/rcs_plots.py /home/user/data/results/rcs docs/hotpath/plots
```

The JSON of every run is in `/home/user/data/results/rcs/` (`runs/`, `pairs-*.json`,
`heading-s7.json`). The ways are also features of `fusion hotpath` (agent noise's harness,
`lab.HotFeatures`).

## Limits

__LIMITS__
