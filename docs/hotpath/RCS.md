# RCS, length and shape on the hot path: a harsher trade study

*Simulated data. Measurements of looks: the test run (seed 7, 12 hours), with every ratio
learned on the base run (seed 3) and judged on the test run. Tracking: the test run behind the
MHT of this repository, first 6 hours for the results and hours 6 to 12 to see what is chance,
library `taught`. Nothing was tuned on the test run.*

## The answer to Justin, in short

- **Justin is right that one look's RCS depends on the geometry.** Two looks of one ship differ by 2.2 dB when the side
  seen changes by under 2°, and by 3.5 dB beyond 45°. A comparison that ignores the geometry scores the same ship as a
  stranger in 16 % of pairs whose geometry changed, against 4 % when it stayed similar. And the simulator's RCS is
  kinder than published measurements, so the study added a harsher RCS.
- **In the tracker, RCS helps only while it is kind.** RCS with length (`rcs-on`) gains the most identity F1 with the
  simulator's RCS (+0.046 to +0.054), but under the harsh RCS that matches the measurements its gain falls to +0.015.
- **Length from the spread of the profile, with no RCS at all (`rcs-off`), is the robust choice.** It gains +0.035 to
  +0.044 with kind RCS and keeps +0.021 under harsh RCS, more than `rcs-on` there. It is 11 bytes at a handoff.
- **Gating RCS by geometry (`rcs-gated`) does not beat length alone**, and the aspect-corrected length, shape numbers
  and the learned embedding do worse than the simple spread.
- **Behind the fusion, every way is within about 0.02 of no features.** The features matter for the tracker's own live
  picture, not for the final entities.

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

What the harsh RCS does to the evidence of one comparison (same pairs as above, the ratio learned again on the base
run with the same RCS; AUC, 0.5 is chance):

| feature | kind | AUC, simulator's RCS | AUC, harsh | against the same entity, simulator's → harsh |
|---|---|---|---|---|
| RCS | ships | 0.75 | 0.64 | 13 % → 16 % |
| RCS | vehicles | 0.56 | 0.52 | 27 % → 22 % |
| RCS | aircraft | 0.69 | 0.56 | 27 % → 24 % |
| length, `look()` | ships | 0.77 | 0.76 | 14 % → 15 % |
| length, `internal/hrr` | ships | 0.82 | 0.78 | 27 % → 27 % |
| length, `look()` | vehicles | 0.58 | 0.55 | 44 % → 53 % |
| length, `look()` | aircraft | 0.74 | 0.65 | 24 % → 39 % |
| top share (shape) | ships | 0.70 | 0.68 | 26 % → 20 % |

- **Harsh RCS takes a third of what RCS tells about ships, and nearly all of it for vehicles and aircraft.** By
  geometry, ship RCS falls from AUC 0.82 to 0.73 where the geometry is similar, and from 0.73 to 0.63 where it differs.
- **The length of a ship from the spread of the profile hardly moves** (0.77 to 0.76). The spread is a power-weighted
  spread of the bins above four times the noise; a ship's echo is far above that along most of its length, so a change
  of the level of the whole echo moves it little. For aircraft and vehicles, with few bins near the threshold, it
  moves more.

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

Identity F1 of the tracker alone, then with the fusion behind it (`fusion eval -hot <way> -tracker-kind mht -library
taught`). In brackets is the tracker's gain over `none` in the same column. "Lab" is the first 6 hours of the test run
(seed 7), with the lab's RCS perturbation off (`normal`) or on (`harsh`). "Simulator" is the first 4 hours of a new day
of seed 7 made by multi-int-sim 43a7b3a, with its `-fluctuation` off or `harsh` (attitude, vibration, multipath,
screening, 1.5 dB of gain for each satellite); both days have no added noise. CPU is the cost of the feature state in
the tracker for each detection, Go on a shared machine (it varies by up to 2x from run to run).

| Way | Lab, normal RCS, 6 h | Lab, harsh RCS, 6 h | Simulator, fluctuation off, 4 h | Simulator, harsh fluctuation, 4 h | CPU, µs per detection | Handoff, bytes |
|---|---|---|---|---|---|---|
| `none` | 0.520 / 0.660 | 0.520 / 0.639 | 0.578 / 0.705 | 0.588 / 0.717 | 0 | 0 |
| `rcs-on` | 0.567 (+0.046) / 0.682 | 0.535 (+0.015) / 0.640 | 0.632 (+0.054) / 0.727 | 0.635 (+0.047) / 0.733 | 103–152 | 21 |
| `rcs-off` | 0.556 (+0.035) / 0.673 | 0.542 (+0.021) / 0.650 | 0.622 (+0.044) / 0.715 | 0.626 (+0.038) / 0.725 | 106–185 | 11 |
| `rcs-gated` | 0.556 (+0.035) / 0.681 | 0.538 (+0.018) / 0.637 | 0.620 (+0.042) / 0.725 | 0.626 (+0.038) / 0.727 | 119–160 | 28 |
| `length` | 0.537 (+0.016) / 0.672 | 0.506 (−0.015) / 0.626 | 0.598 (+0.020) / 0.718 | 0.605 (+0.017) / 0.719 | 174–361 | 43 |
| `learned` | not run | not run | 0.595 (+0.017) / 0.718 | 0.595 (+0.007) / 0.725 | 956–1429 | 45 |

![Gain over no features, by way and RCS model](plots/trade-gain.png)

Also run on the lab arms:

| way | lab, normal | lab, harsh | handoff bytes |
|---|---|---|---|
| `length-shape` | 0.528 (+0.008) / 0.651 | 0.484 (−0.036) / 0.579 | 63 |
| `length-gated` | 0.536 (+0.016) / 0.679 | 0.503 (−0.017) / 0.622 | 60 |

And hours 6 to 12 of the lab test run, normal RCS, to see what is chance: `none` 0.512 / 0.679, `rcs-on` 0.546
(+0.034) / 0.688. The gain of `rcs-on` moves by 0.012 between the two windows, so differences of about 0.01 are chance.

- **`rcs-on` is best while RCS is kind, and falls behind when it is not.** Under the lab's harsh RCS its gain drops
  from +0.046 to +0.015. The simulator's own harsh switch is milder than the lab's (in the simulator's own checks a
  repeat look differs by 2.5 dB rms; the lab's harsh gives 6.4 dB between two looks of one ship within 2°), and there
  `rcs-on` keeps +0.047.
- **`rcs-off` keeps most of its gain in every arm** (+0.035 to +0.044, and +0.021 under the lab's harsh RCS, the best
  way there). It reads no RCS, only the spread of the profile.
- **`rcs-gated` gains what `rcs-off` gains.** With length in the state, RCS against a look of the same geometry adds
  nothing that shows.
- **The richer single-look features lose.** The length of `internal/hrr` gains less and turns negative under harsh
  RCS; adding shape numbers is the worst way in both lab arms. The likely reason, not proven: they keep a sharp belief
  (40 lengths, or four shape numbers with tight spreads) fitted to the simulator's normal RCS, so when the RCS or the
  course is off they are confidently wrong, where the simple spread keeps a wide variance. They measure a ship better
  (EXTRACT.md) but tell near tracks apart worse.
- **The CNN's embedding and class (`learned`) gain the least** where it was run (+0.017 and +0.007 on the
  simulator's two days) and cost the most (1 to 1.4 ms per detection in Go). Most of that cost is running the
  network, which the gate runs anyway, so the two could share one run. Why it gains so little is not settled. Its
  embedding was trained to bring looks of one entity together, but one chip changes with the aspect as the RCS does,
  and the network and its ratio were both fitted on the base run, so the ratio trusts it more than the test run
  bears out. It was not run on the lab arms.
- **Behind the fusion every way is within about 0.02 of `none`**, and the order of the ways is not the same in every
  arm. Under the lab's harsh RCS, `rcs-off` keeps the most there too (+0.011, against +0.001 for `rcs-on`).
  The fusion reads the features itself, with everything that comes after.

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

1. **First, the noise gate** (NOISE.md and REPORT.md): at 10x noise it is worth ten times what any feature in the state
   is worth.
2. **If one feature goes into the production tracker's state, make it length from the spread of the profile**
   (`rcs-off`): a log length and its variance for each track, a Kalman-like update, a Gaussian ratio in the
   association score. It is robust to the RCS model, cheap, and 11 bytes at a handoff. Its gain is modest (+0.02 to
   +0.04 identity F1 of the tracker alone) and mostly disappears behind the fusion.
3. **Do not put raw RCS in the state.** Its gain is the largest only while RCS is steady, and real RCS from one look is
   not, as Justin said. If the production radar's RCS proves steady on real data (look-to-look spread of the same ship
   under about 3 dB), add it gated by geometry, as `rcs-gated` does, and keep RCS for the fusion otherwise.
4. **Leave aspect-corrected length, shape and the learned embedding to the fusion**, where many looks of known geometry
   are compared at leisure.
5. **Heading from one look's extent** is worth a trial for new ship tracks (two hypotheses of heading), not built here.

## What a C++ developer would build

- **The length state** (`internal/hotstate/attr.go`, way `rcs-off`, the length half of `fusion.Attributes`): for each
  track a log length `l` and its variance `p`. For each detection, take the bins of the HRR profile above four times
  the noise, and the spread of their range weighted by power above noise: extent = sqrt(12·variance − (res/2.355)²),
  at least half the resolution. Divide it by the share of the length that the line of sight sees at the track's
  course, for a box a fifth as wide and a fifth as high as it is long: (|cos a| + 0.2|sin a|) cos g + 0.2 sin g. That
  is the look's log length, with a sigma of 0.25 + res/extent + min(course doubt in degrees / 60, 1). The association
  score adds the log of a Gaussian ratio: the look under the track's `l` with variance `p + sigma²`, against the look
  under the spread of all looks of its search mode (kept as the tracker runs, with a prior). Taking the look updates
  `l` and `p` as a scalar Kalman filter. The total is limited to −12 and +6.
- **The state is copied for each branch of the MHT** (three numbers) and sent at a handoff (11 bytes with a version
  byte).
- **If RCS is ever added**, the gated table of `internal/hotstate/gated.go`: cells by sector of side and band of
  grazing, a comparison only within 20° and 8°, and a variance that grows with the change of geometry, time and
  satellite, fitted for each mode.

## How to run it

```sh
fusion rcs -i s7-12h.gob.zst -o looks-s7.csv.gz [-harsh harsh] [-learned]   # every look with its truth
python3 docs/hotpath/rcs_pairs.py -train looks-s3.csv.gz -test looks-s7.csv.gz -o pairs-normal.json
python3 docs/hotpath/rcs_heading.py looks-s7.csv.gz internal/hrr/models/length.json heading-s7.json
fusion eval -i s7-12h.gob.zst -hours 6 -brief -tracker-kind mht -library taught -hot rcs-gated -rcs-harsh harsh -o x.json
fusion eval ... -hours 12 -from 6 ...                                          # the second window
sim hifi -run runs/h -seed 7 -duration 12h -speed 0 -noise-ratio 0 -fluctuation harsh   # multi-int-sim 43a7b3a: the simulator arm
fusion record -run runs/h -o s7-harsh.gob.zst && fusion eval -i s7-harsh.gob.zst -hours 4 -brief -tracker-kind mht -library taught -hot rcs-off -o y.json
python3 docs/hotpath/rcs_plots.py data/results/rcs docs/hotpath/plots
python3 docs/hotpath/trade_plots.py data/runs docs/hotpath/plots                 # from the bundle below
```

The JSON of every run of the trade study, the pair results and the heading results are bundled in
`docs/hotpath/results/runs.tar.gz` (`runs/rcs/lab/` for the lab arms, `rcs/sim/` for the simulator's days, `rcs/pairs-*.json`,
`rcs/heading-s7.json`; `mkdir -p data && tar xzf docs/hotpath/results/runs.tar.gz -C data/`). The ways are also features of `fusion
hotpath` (`lab.HotFeatures`).

## Limits

- **Simulated data**, one test seed, and 4 to 6 hours for each arm. Differences below about 0.01 to 0.02 identity F1
  can be chance.
- **The harsh RCS models are guesses** fitted to published figures, not to Justin's radars. The real RCS may be
  steadier (a band-averaged profile power) or harsher (narrowband RCS, strong flashes).
- **The ways were run on clean days**, with only the radar's own false alarms, not on the noisy recordings of the
  noise sweep. With the gate in front, the noise that reaches the tracker is mostly target-like, so the features may
  help a little more there; not measured.
- **The MHT is this repository's.** The production tracker's score and gating may use the features differently.
- **The ratios were fitted with perfect tracks** on the base run. A track that has taken a wrong look carries a
  slightly wrong state, which the fitted variances do not know about.
- **CPU was measured in Go on a shared machine**, and varies by up to 2x between runs of the same way.
