# RCS, length and profile shape over many looks: what they say about identity

*First version. Simulated data: the test run (seed 7, 6 hours, 109,172 radar looks, today's
noise of about 5 %) behind the MHT. Only two things were learned, both on seed 3: the class's
mean RCS against aspect and the scale of length from HRR. Script:
`scripts/multilook/rcs_study.py`; numbers: [results/multilook-rcs.json](results/multilook-rcs.json).*

Justin's point: RCS depends strongly on aspect, so the same ship can look quite different from
another satellite minutes later, and RCS should only be compared between similar geometries.
This study measures how much the RCS, the length from HRR and the profile shape of one entity
change with geometry, and how that compares with the difference between entities.

## The answer in short

**RCS tells classes apart, not entities.** The RCS of one entity changes less with aspect than
feared: median |ΔRCS| between two of its looks is 1.2 dB (ships) to 2.0 dB (vehicles) at the
same aspect, and 1.7 to 3.2 dB at any aspect. But another entity of the same class, at the same
geometry, differs by about as much: 1.4 dB (ships) to 2.6 dB (vehicles). Another class differs
by 4 to 8 dB. So gating by geometry does not rescue RCS for joins: the ROC AUC of same against
other entity of the class is 0.51 at any geometry and 0.52 with aspect within 5°, the same
bandwidth and grazing within 5°.

**Length from HRR is a good size feature for ships and a weak identity feature.** The error of
one look is 8 % for ships, 22 % for aircraft and 50 % for vehicles (median). Entities of one class
differ in length by only 3 to 5 % in the simulator, so length cannot tell them apart (AUC 0.55).

**Profile shape is the only identity cue, and only at matched geometry, for big ships.** Two
profiles of one entity stay more alike than those of two entities of its class only within about
8° of aspect for ships over 40 m, 5° for things of 10 to 40 m and 2° for smaller ones. With the
tracker's aspect within 5°, AUC is 0.60 overall, 0.62 to 0.68 for the big ship classes and
about 0.5 for vehicles and aircraft.

**Between the tracker's window groups, nothing tells same-class entities apart** (AUC 0.51 to 0.52
for RCS, shape and length, at every gate): the tracks that break are of things that turn, and
across a break the tracker's aspect is too poor for the shape to match. Against any entity of the domain the groups' RCS and
length give AUC 0.64 to 0.70, which is the class and size.

**Matched looks are common enough.** In 30 minutes an entity shows 4 to 5 sides 10° apart
(median), and 51 to 68 % of windows hold two looks from different passes within 10°. Of pairs of
window groups, 52 % have at least one pair of looks at matched geometry with 10°, 38 % with 5°;
81 % and 68 % for ships.

What I advise:

1. **Do not use RCS, nor RCS less the class's mean at that aspect, to join identities.** Keep it
   where it is: class and size evidence through the library, which already models aspect.
2. **Use many looks for class and size, not identity.** The gain from several aspects is that
   more sides and more lengths come in; each look's length and RCS add evidence about the class.
3. **If a shape term is added to joins, gate it hard and weigh it little**: same bandwidth, the
   tracker's folded aspect within 5° (10° for ships over 40 m), grazing within 3 to 5°, and only
   for ships. An AUC of 0.62 to 0.68 is a weak cue: a small term, never one that decides alone.
4. **Grazing matters as much as aspect.** A gate on aspect without one on grazing lets in most of
   the spread (see below). Different bandwidths should not be compared at all for shape.
5. **Measure identity features with the classes balanced.** Without it, my first pass found AUC
   0.57 for RCS and 0.67 for length at 10°: ships have many pairs and small differences, vehicles
   the opposite, so a score wins by telling a ship's pair from a car's pair.

## How the RCS of one entity changes

Pairs of looks of one true entity, all pairs (at most 150 looks of an entity), with the same
bandwidth and grazing within 5°. Folded aspect is degrees from the nose, 0 to 180. Median
|ΔRCS| in dB; each bin holds 1,200 to 320,000 pairs, and 90 % bootstrap intervals of the
pooled medians are ±0.05 dB.

| Difference of aspect | 0-1° | 1-2° | 2-5° | 5-10° | 10-20° | 20-40° | 40-90° | 90-180° |
|---|---|---|---|---|---|---|---|---|
| ground, true aspect | 2.0 | 2.2 | 2.2 | 2.3 | 2.5 | 2.7 | 3.1 | 3.2 |
| sea | 1.2 | 1.2 | 1.2 | 1.3 | 1.4 | 1.6 | 1.8 | 1.7 |
| air | 1.6 | 1.7 | 1.8 | 1.6 | 1.8 | 1.7 | 1.9 | 1.7 |
| ground, tracker's aspect | 2.1 | 2.4 | 2.4 | 2.4 | 2.5 | 2.7 | 3.0 | 3.1 |

The tails grow more: the 90th percentile for vehicles goes from 6.1 dB to 10 dB. Most of that is
the flash of a flat side at broadside and at the nose: the class mean of a car is 7 dBsm at most
aspects and 15 dBsm within 10° of broadside.

![RCS against aspect](plots/multilook/rcs-vs-aspect.png)
![Class mean RCS against aspect](plots/multilook/class-rcs-vs-aspect.png)

At matched aspect (within 5°) and the same bandwidth:

| What else differs | Median |ΔRCS| | Pairs |
|---|---|---|
| grazing 0-1° / 1-2° / 2-5° / 5-10° / 10-20° / over 20° | 1.3 / 1.4 / 1.6 / 1.9 / 2.1 / 2.6 dB | 44,000 to 86,000 each |
| same satellite and pass / same satellite, other pass / other satellite | 1.4 / 1.4 / 1.4 dB | 53,028 / 2,009 / 129,718 |
| other bandwidth (grazing within 5°) | 2.1 dB, against 1.4 | 7,450 (mostly ships seen in the ground mode) |
| time between looks: under 1 min / 10-60 min / 1-3 h / over 3 h | 1.3 / 1.5 / 1.3 / 1.4 dB | 25,000 to 67,000 each |
| time between looks: 1-10 min | 1.9 dB | 4,266, another mix of domains |
| the mirror side (folded aspect alike, the other side) | 1.5 dB, against 1.3 on the same side | 50,288 |

The satellite and the time do not matter once the geometry is the same: the simulator does not
change an entity over time. The measurement alone (`rcs_sigma_db`, median 0.9 dB) would give a
median of 0.9 dB, so most of the spread at matched geometry is the fine structure of the sum,
not noise.

![Other factors](plots/multilook/rcs-factors.png)

Other entities at matched geometry (true aspect within 5°, grazing within 5°, same bandwidth),
median |ΔRCS|:

| | ground | sea | air |
|---|---|---|---|
| same entity | 2.2 | 1.2 | 1.7 |
| other entity, same class | 2.6 | 1.4 | 1.8 |
| other class | 4.5 | 7.6 | 4.1 |

## How much identity RCS, length and shape carry

Pairs of looks 5 minutes to 2 hours apart, both with a course from the tracker. Positives: the
same entity. Negatives: another entity of the same class, near enough to be it (as the groups
file judges: speed of the domain times the gap, plus 20 km). The negatives are weighted to the
positives' mix of classes. ROC AUC with a 90 % bootstrap interval over entities. Gates use the
tracker's aspect, the same bandwidth and grazing within 5°.

| Gate | RCS | RCS less class mean at aspect | length from HRR | profile shape | positive pairs left |
|---|---|---|---|---|---|
| any geometry | 0.506 (0.497-0.515) | 0.508 | 0.515 | 0.509 | 100 % |
| aspect within 20° | 0.516 (0.508-0.524) | 0.511 | 0.536 | 0.547 | 10.2 % |
| aspect within 10° | 0.517 (0.509-0.524) | 0.517 | 0.544 (0.528-0.557) | 0.585 (0.571-0.597) | 5.3 % |
| aspect within 5° | 0.516 (0.508-0.524) | 0.514 | 0.552 (0.537-0.567) | 0.601 (0.587-0.615) | 2.7 % |
| true aspect within 5°, same side | 0.528 | | | 0.662 (0.645-0.676) | |

The class mean of RCS against aspect comes from seed 3, by class, bandwidth and 5° of aspect,
smoothed. It helps nothing at matched geometry, as it should, and barely at any geometry (0.506
to 0.508), because the spread that it takes away is small beside the spread that is left.

By class, with aspect within 10°: shape gives 0.68 for bulk carriers and tankers, 0.64 container
ships, 0.62 ferries and frigates, 0.53 fishing and patrol boats, 0.47 to 0.53 for every vehicle
and 0.50 to 0.55 for aircraft. Length gives 0.57 to 0.61 for the big ships, 0.50 to 0.56 for the
rest. RCS gives 0.47 to 0.53 for every class.

![Identity AUC by gate](plots/multilook/identity-auc.png)

**Does an entity keep its own offset?** If each entity had its own RCS or length offset from its
class, many looks averaged would find it even when one look cannot. Split each entity's looks
(with 10 or more) into its first and second half in time and correlate the two halves' means
across entities of a class: for RCS less the class mean, r = 0.14 (0.07-0.20) for vehicles, 0.05
(-0.11-0.21) for ships, 0.10 (-0.03-0.23) for aircraft; for length, 0.14, 0.12 and 0.06. So at
most about a seventh of the spread between entities is their own; the rest changes with the
looks. In the simulator an entity differs from others of its class only by its layout (one of
six), ±2 % of size and the phase and strength of each part, and that barely reaches the RCS.

**Pairs of window groups** (30 minutes of one track; pairs of different tracks up to 2 hours
apart, 121,403 pairs of which 15,678 are the same entity). For a pair of groups only its pairs of
looks at matched geometry count: RCS as the mean |ΔRCS| over them, shape as the mean Alike over
up to 8 of them; length is the difference of the groups' median lengths.

| Gate | pairs of groups with a matched pair (ground / sea / air) | matched look pairs (median) | RCS, hard | shape, hard | RCS, any class | length, any class |
|---|---|---|---|---|---|---|
| none (medians of the groups) | 100 % | | 0.513 | | 0.695 | 0.667 |
| aspect within 20° | 65 % (59 / 91 / 57 %) | 4 | 0.515 | 0.516 | 0.640 | 0.669 |
| aspect within 10° | 52 % (45 / 81 / 43 %) | 3 | 0.519 | 0.517 | 0.637 | 0.668 |
| aspect within 5° | 38 % (32 / 68 / 29 %) | 2 | 0.521 | 0.523 | 0.634 | 0.664 |
| true aspect within 5°, same side | 25 % (20 / 45 / 18 %) | 2 | 0.534 | 0.556 | 0.651 | 0.661 |

"Hard": against other entities of the same class, classes balanced; intervals are ±0.01. "Any
class": against all negatives of the groups file (same domain, nearby), domains balanced. Pairs
of ship groups of the same entity are few (436 at 10°), and shape for ships between groups is
0.49 (0.44 to 0.54), not the 0.62 to 0.68 of pairs of looks. Two reasons. The tracks that break,
and so make such pairs, are mostly of patrol boats, frigates, ferries and fishing boats, which
turn and are small; big merchant ships keep their tracks. And the tracker's aspect is what fails
across a break: matched by the true aspect (same side, within 5°, last row), shape between ship
groups gives 0.60 (0.53 to 0.67) and 0.56 over all domains, though only a quarter of the pairs of
groups have such a pair of looks.

## Length from HRR

The extent is the stretch of bins above 4.6 times the noise and 20 dB under the peak, across
gaps as the simulator's own reading (4 m in the ground mode, up to 60 m at sea), less the
resolution. Length is extent over |cos aspect|, where |cos aspect| > 0.5 (the tracker's aspect),
divided by a scale learned on seed 3 (0.52 ground, 0.88 sea, 0.67 air: the ends of vehicles
hold little). On seed 7:

| | looks with a length | median error | 75th percentile | with the true aspect |
|---|---|---|---|---|
| ground | 62 % | 50 % | 76 % | 53 % |
| sea | 77 % | 8 % | 18 % | 8 % |
| air | 57 % | 22 % | 41 % | 23 % |

The tracker's aspect costs nothing here. For vehicles the error is as large as the difference
between a car and a box truck; for ships one look gives the length to within a tenth.

## Profile shape against aspect

Alike (as `internal/fusion/alike.go`: amplitudes above the noise, the best correlation over
shifts of ±3 bins) between two looks of one entity, the same bandwidth, grazing within 3°, on the
same side, by the difference of true aspect. Median; 1,200 to 4,000 pairs in each bin.

| Length | 0-0.5° | 0.5-1° | 1-2° | 2-3° | 3-5° | 5-8° | 8-12° | 12-20° | 20-40° | other entity of the class, within 5° |
|---|---|---|---|---|---|---|---|---|---|---|
| under 10 m | 0.82 | 0.76 | 0.74 | 0.71 | 0.70 | 0.68 | 0.65 | 0.63 | 0.60 | 0.72 |
| 10-40 m | 0.75 | 0.69 | 0.67 | 0.67 | 0.64 | 0.62 | 0.60 | 0.58 | 0.55 | 0.63 |
| over 40 m | 0.92 | 0.92 | 0.91 | 0.90 | 0.88 | 0.85 | 0.81 | 0.76 | 0.69 | 0.82 |

The shape of one entity falls below that of another of its class after about 2° for small
things, 5° for middle ones and 8° for ships over 40 m, where it starts far above (0.92 against
0.82). Medians of 4,000 pairs move by about ±0.01 from one sample to the next. That is slower than coherent speckle
alone would give (a fraction of a degree for 20 m at X band), because the bins are averaged over
three intervals, Alike compares amplitudes of bins, not phases, and the big scatterers stay where
they are. At the same aspect (within 2°) with another bandwidth, Alike is 0.74 against 0.90 with
the same bandwidth.

![Shape against aspect](plots/multilook/shape-vs-aspect.png)

## Noise

**Today's noise** (dev7: 5,855 looks, 5.4 %, nearly all `false_alarm`; 0.8 % of them in a track)
is easy to tell from real looks by one look: SNR gives AUC 0.99 (noise sits at the threshold, 18
dB), the number of bins over 6 times the noise 0.98 (median 0 against 13), RCS 0.91 (6 dBsm
against 18), extent 0.91 (0.3 m against 8 m). Its profile has no bin strong enough for Alike,
which gives 0 against any real look.

![Noise looks](plots/multilook/noise-looks.png)

**The new noise** (seven kinds, fixed places; `rcs_study.py -noise 0.1,1,10`, results in
[results/multilook-rcs-noise.json](results/multilook-rcs-noise.json)). Seed 3 sets the direction
of each feature and trains two models of one look on eight features of the profile (RCS, SNR,
extent, RCS per metre of extent, the strongest bin's share, bins over 6 times the noise, the share
of the chip above the noise, and how even the power is over the extent); seed 7 measures them.
The real looks are the same at every ratio. At ratio 0.1 (seed 7: 10,125 noise looks, 3.5 % of
them in a track), medians:

| | looks | RCS (dBsm) | extent (m) | strongest bin's share | share of chip above noise | std/mean over extent | left at 95 % of real kept: line / trees | Alike with a real look |
|---|---|---|---|---|---|---|---|---|
| real | 103,317 | 17.5 | 8.0 | 0.12 | 0.12 | 1.31 | | 0.56 (another entity) |
| false_alarm | 4,535 | 3.9 | 0.2 | 0.06 | 0.01 | 0.00 | 7 % / 0.4 % | 0.00 |
| sea_spike | 2,006 | 14.8 | 3.3 | 0.30 | 0.03 | 0.54 | 47 % / 1.2 % | 0.40 |
| coast_clutter | 1,058 | 17.3 | 35.6 | 0.02 | 0.14 | 0.77 | 31 % / 0.2 % | 0.39 |
| land_clutter | 1,726 | 9.5 | 4.3 | 0.03 | 0.04 | 0.65 | 40 % / 2.0 % | 0.35 |
| rain_clutter | 502 | 17.0 | 18.8 | 0.03 | 0.14 | 0.72 | 18 % / 0.2 % | 0.37 |
| wind_turbine | 50 | 15.3 | 0.8 | 0.43 | 0.04 | 0.81 | 100 % / 64 % | 0.58 |
| clutter_discrete | 248 | 12.8 | 4.9 | 0.22 | 0.05 | 1.39 | 94 % / 46 % | 0.43 |

RCS alone separates little (AUC 0.80 over all noise): clutter is as strong as small targets. What
separates is the shape: spread clutter is too even (std/mean 0.5 to 0.8 against 1.3) and its
strongest bin holds too little; spikes, turbines and the look-alikes are too peaked and too short.
Noise lies on both sides of real looks, so a linear model of one look leaves much (AUC 0.947, 26
% of noise left when 95 % of real looks are kept), and boosted trees on the same eight features
leave little (AUC 0.993, 2.2 % left; 16 % when 99 % of real looks are kept). What stays is the
look-alike clutter and the turbines, as the simulator intends. Fixed places hardly repeat at this
ratio (809 places, almost all seen once).

![Noise kinds](plots/multilook/noise-kinds-ratio0.1.png)

## Aspect coverage

Per true entity and true aspect (the tracker's gives nearly the same):

| | looks (median) | sides 10° apart (25/50/75 %) | span of folded aspect | two looks within 10°, other passes |
|---|---|---|---|---|
| one pass: ground / sea / air | 2 / 3 / 2 | 1-2-2 / 1-2-2 / 1-2-3 | 16° / 17° / 23° | (any two) 45 / 64 / 44 % |
| 30 min | 7 / 12 / 6 | 3-4-6 / 4-5-6 / 2-4-6 | 126° / 141° / 109° | 56 / 68 / 51 % |
| 2 h | 16 / 45 / 15 | 4-8-11 / 9-10-12 / 4-7-9 | 163° / 168° / 153° | 80 / 94 / 78 % |
| 6 h | 42 / 96 / 43 | 8-12-15 / 11-14-15 / 6-12-14 | 175° / 175° / 171° | 93 / 94 / 91 % |

One pass gives one or two sides: the geometry hardly moves in a few minutes. Many sides come
from many satellites, not from turns: ships turn least but show the most sides, as they are seen
in the most passes. The tracker's aspect is off by 5.8° for vehicles (median; 90th percentile
34°), 0.6° for ships and 0.5° for aircraft, so for vehicles a 5° gate is mostly a gate on noise.

![Aspect coverage](plots/multilook/aspect-coverage.png)

## What this does not show

- The simulator and these features share the model of the profile: its bins, window, noise and
  averaging. Real entities differ more from each other than three random details of a shared
  layout (cargo, fittings, damage), so identity may be easier in reality; real clutter,
  multipath and motion of the sea would make it harder. Neither is measured here.
- Only pairs were scored. A learned comparison of whole groups (the other agents' work) may find
  more than pairs do, but the split halves above say that little is there to find in RCS and
  length.
- The noise part covers today's noise only, until the new recordings are in.
- Length uses no width: with |cos aspect| > 0.5 the error of leaving it out stays under 1.7 W/L.
