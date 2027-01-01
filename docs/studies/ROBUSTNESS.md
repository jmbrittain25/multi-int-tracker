# Bad data, late data and how often radar must look

*All numbers come from simulated data. The bad-data study uses one 4-hour run over the eastern
Mediterranean (seed 3, about 1,640 things that moved, 760 of them sending self reports), made
worse in 24 ways. The revisit study uses a notional radar over south Cyprus. Nothing here was
measured on real sensors.*

**Lying self reports are caught, but the fusion barely needed it.** The consistency checks found
94 to 96 % of copied addresses, about half of false positions and false types, and a third of
changed addresses. With 5 or 20 % liars, 74 to 100 % of what they reported was right. On clean
data they raised 4 false alarms in 4 hours. Learned trust in self reports falls as lying grows:
from 96 % to 81 % for place, and from 99.5 % to 78 % for address, at 20 % liars of each kind.
Fused identity F1 still only falls from 0.723 to 0.698 at that level, because a report never
outweighed radar. Trust wins back 0.010 of that loss. It wins back all of it when addresses are copied, where the loss is
largest.

**Late data costs what is known now, not what is known later.** If every late feed arrived at
once, the place of 35 % of moving things would be known now, against 32 % as simulated. An hour
later, both reach 54 %. Feeds 8 times later still reach 48 %.

**Radar revisit matters most for vehicles.** With a look every 10 s, ground vehicles stay within
100 m of their track 82 % of the time. At 30 s it is 62 %, and at 60 s 44 %. Ships hardly care:
97 % within 200 m even at one look a minute. Looks faster than 5 s gain little and, with the
stand-in tracker, bring false and duplicate tracks. Swaps between entities stay about the same
from 1 s to 2 min.

## Contents

- [How the checks work](#how-the-checks-work)
- [The scenarios](#the-scenarios)
- [Finding liars](#finding-liars)
- [What trust learned](#what-trust-learned)
- [Two faults, fixed](#two-faults-fixed)
- [Classifiers and sensor offsets](#classifiers-and-sensor-offsets)
- [Tracking with bad data](#tracking-with-bad-data)
- [Late feeds](#late-feeds)
- [How often radar must look](#how-often-radar-must-look)
- [What this does not show](#what-this-does-not-show)
- [Next steps](#next-steps)
- [Run it again](#run-it-again)

## How the checks work

Code: `internal/fusion/check.go`, `trust.go`, `trusted.go`, `images.go`, `offsets.go`, `radar.go`.

**Radar is the measure.** A radar return comes from something that is there, and nothing can
choose not to make one. Every other claim is held against the radar's *pieces*: stretches of
track that are made of detections alone. A claim is never judged against a fused entity, which
the claim itself may have helped to build. Radar's own trust is fixed at 0.99. It is not learned.
What is learned for radar is how far each radar sensor is off from the others (registration).

**Each source and each claim has its own belief.** A source is one address of the self reports,
or one sensor of a feed. Its claims are kept apart: *place*, *kind and size*, and *identity*. Each
belief is the log odds that the source cannot be believed in that respect. Each judged claim adds
evidence. Older evidence fades by 3 % with every new claim, so a source that stops lying is
believed again in time. A new source starts from the share of unsound sources in its feed so far,
kept between 2 and 30 %, so that one bad feed does not condemn every new source. The trust of a
feed is one minus that share.

| Lie | How it is found |
|---|---|
| False position | Radar's pieces near the reported place, moving as reported, are compared with how many would be there by chance. If radar instead sees something moving the same way at a fixed offset, that is strong evidence. Radar misses much, above all what flies or drives, so a finding on absence alone is made only for ships, or after 10 unsupported reports in a row. |
| Copied address | Two things send one address by turns: the reports split into two threads that cannot be one thing. |
| Changed address | A new address starts where an old one stopped, moving the same way, on the same radar track or with the same rare hull size. |
| False type | The kind and size stated are held against what radar's looks at the pieces say, each part apart, and the worst counts. |

**A change of address leaves a lasting mark.** Once a change is found, both addresses are doubted
in identity at 0.9 or more, whatever the reports that follow say: they show only that the new
address is used steadily, which a liar does too. The mark wears down only with radar that holds
the thing from one of its reports to the next on the same track, which ties the reports to one
thing. It halves with each 24 hours of such radar; time without radar does not count, and a gap
between two reports counts for an hour at most. It does not fade otherwise and is kept from one
run to the next. In the identity trust of the feed, a thing with two addresses counts once.

Classifiers and signals are judged in a different way. The checks compare how sure a classifier
says it is with how often it is right, and estimate a constant offset for each sensor. That
offset comes from where its claims meet radar pieces.

**A classifier is judged only by references that it had no part in** (code: `images.go`). Each
thing in an image is paired with what was there at the time: a radar piece, or a sender whose
reports put it there (between two reports at rest at one place, or one report close in time). It
is paired only when each is the only one near enough to be the other. The things of one image
share the error of its geolocation: where two or more of them meet references at the same offset,
that offset is taken to be the image's and is taken out. Otherwise the place is taken to be as far
off as the images of that classifier have shown themselves to be (30 m on each axis before any
image was measured), and a wider berth is kept. The reference is what radar's looks say of the
piece (size, RCS and HRR, through the fusion's library) and what the sender states of its kind,
but only if its word on its kind is trusted: doubted below 10 %, never seen to state another kind,
and with no standing finding of a false type. A new sender starts from the share of false kinds
in its feed, so where many lie, only senders that radar bore out are references. The classifier
is right if its class is among those that the reference cannot tell apart, and wrong if the
reference all but rules it out. Where the reference is not sure of a few classes, nothing is
judged: a classifier that disagrees with a doubted sender, where radar cannot tell, is neither
blamed nor credited.

**What trust does in the fusion.** A stream of self reports whose places are doubted (above 0.9)
matches nothing until the doubt falls below 0.5 again. Above 0.5, its places are made less sure.
A doubted kind counts for less. A known sensor offset is taken out. An overconfident classifier's
probabilities are softened, and one that is often wrong counts for less. A feed is never switched
off.

`fusion run` has this on by default (`FUSION_TRUST=off` turns it off). It saves what it learned for
the next run (`FUSION_TRUST_STATE`; `FUSION_TRUST_FRESH=true` starts over). Each scenario below
starts fresh.

## The scenarios

All from `scripts/studies/robustness.py`, settings as in
[QUALITY.md](https://github.com/jmbrittain25/multi-int-sim/blob/main/docs/hifi/QUALITY.md)
of multi-int-sim. Lies begin at a moment of their own after the first hour and last to the end.
Scenarios that test lies or damage were scored twice, with and without trust. Those that test
delays or missing feeds were scored with trust only.

| Name | What was made worse |
|---|---|
| clean | nothing |
| fp05, fp20 | 5 % or 20 % of those that report send places 5 to 40 km off |
| ci05, ci20 | ... send the address of another that reports steadily |
| ic05, ic20 | ... take a new address |
| ft05, ft20 | ... state another kind, half of them with a matching size |
| all01, all05, all20 | all four lies, 1, 5 or 20 % each |
| classifiers | the image classifier states sharpened probabilities (power 3) and gives a confident wrong answer 30 % of the time; signals name the wrong emitter 20 % of the time |
| offsets | each radar and imagery sensor off by a constant of its own (100 m one sigma, each axis); signals localisers 900 m east and 600 m south |
| everything | all of the above at once, milder, with radar losses and jitter and a self-report outage |
| lat-none, lat-x3, lat-x8 | signals, imagery, classifier and self reports at once, or 3 or 8 times later than usual |
| radar-late | radar files 30 to 90 s later than usual, out of order |
| no-reports, no-signals, no-imagery, radar-only | feeds left out |
| gaps | a fifth of radar lost, and no self reports or signals for an hour |

## Finding liars

![Share of liars found and share of findings that are right](plots/lies.png)

*A liar counts if it told the lie in at least 3 reports that came in, and, for a changed address,
if its old address was heard first. A finding is right if the source it names told that lie.*

| Lie, 20 % of reporters | Liars | Found | Findings | Right | Hours from first lie to finding, median |
|---|---|---|---|---|---|
| False position | 175 | 81 (46 %) | 83 | 81 (98 %) | 1.6 |
| Copied address | 162 | 153 (94 %) | 164 | 164 (100 %) | 0.6 |
| Changed address | 107 | 39 (36 %) | 39 | 39 (100 %) | 0.4 |
| False type | 160 | 97 (61 %) | 114 | 104 (91 %) | 0.4 |

- **Copied addresses are the easiest.** Two things cannot be in two places with one address.
- **False positions are found when radar can say so.** About half are never found. The rule
  takes radar's silence as proof only for ships, or after a long run of misses, because radar
  often misses vehicles and aircraft. That keeps false alarms of this kind to 1 to 6 per run.
- **Changed addresses are found only where the old one is linked to the new one.** That needs
  the same radar track or the same rare hull. A new address that starts while nothing tracks the
  thing looks like a new one.
- **False types are right 74 to 91 % of the time** at 5 and 20 % liars, but only 2 of 5 at 1 %.
- **False alarms on clean data: 4 in 4 hours** (2 false positions, 2 false types), out of about
  760 reporters. Scenarios without lies have 2 to 9; the most come with feeds 8 times later,
  where reports arrive out of order. Where false types are told, about 10 honest sources are
  blamed for a false type, against 2 on clean data. A likely reason: a new source starts from
  the share of liars in its feed, so with many liars it starts with less trust.

All findings, kinds and scenarios are in the [tables](#tables) below.

## What trust learned

![Trust learned in each claim of self reports, as lying grows](plots/trust.png)

| Scenario | Self reports: place | identity | kind and size | Classifier | Signals |
|---|---|---|---|---|---|
| clean | 0.958 | 0.995 | 0.983 | 0.866 | 1.000 |
| fp20 | **0.801** | 0.995 | 0.982 | 0.859 | 1.000 |
| ci20 | 0.961 | **0.775** | 0.983 | 0.866 | 1.000 |
| ic20 | 0.958 | 0.994 | 0.984 | 0.866 | 1.000 |
| ft20 | 0.943 | 0.995 | **0.807** | *0.774* | 1.000 |
| all20 | 0.811 | 0.780 | 0.831 | *0.759* | 1.000 |
| classifiers | 0.958 | 0.995 | 0.983 | **0.651** | 0.961 |
| offsets | 0.957 | 0.995 | 0.981 | *0.743* | 1.000 |

Each claim falls where its lie is told, and the others stay where they were. This table is of
the first version of the checks, which had two faults. Both are fixed now; the four scenarios that
show them were run again, see [two faults, fixed](#two-faults-fixed).

- **Changed addresses left no mark on trust in identity** (ic20: 0.994). A change counted against
  the new address once, when it was found, and the steady reports that followed under that
  address earned the trust back within the run. Now: 0.953.
- **The classifier was blamed for what others did** (in italics). Its answers were held against
  a self report nearby, when there was one, before radar. So false types in reports lowered its
  trust from 0.866 to 0.774, though it was as good as ever. In *offsets*, misplaced images paired
  with the wrong report or piece, and its trust fell to 0.743. The truth is 0.91 in both. Now:
  0.958 on clean data, 0.871 with false types, 0.960 with offsets.

## Two faults, fixed

Run again with the same recordings (4 hours, seed 3); the first version, run again on them, gives
the published numbers to the last digit. How the checks work now is
[above](#how-the-checks-work).

| Scenario | Classifier trust, before → after | Optical classifier judged, before → after | of them wrongly blamed | wrongly credited | Estimated right, before → after | Truly right, all of its answers |
|---|---|---|---|---|---|---|
| clean | 0.866 → 0.958 | 32 → 9 | 3 → 0 | 0 → 0 | 0.88 → 0.98 | 0.91 |
| ft20, false types | *0.774* → 0.871 | 25 → 6 | 6 → 1 | 0 → 0 | 0.77 → 0.85 | 0.91 |
| ic20, changed addresses | 0.866 → 0.958 | 32 → 9 | 3 → 0 | 0 → 0 | 0.88 → 0.98 | 0.91 |
| offsets | *0.743* → 0.960 | 23 → 8 | 6 → 0 | 0 → 0 | 0.71 → 0.98 | 0.91 |

![How the optical classifier was judged, before and after](plots/classifier.png)

The radar-imaging classifier was judged 7 times before and 3 or 4 times after; before, 3 of the
7 on clean data were wrongly blamed, after none was.

| Scenario | Identity trust of self reports, before → after | Changed addresses found | Fused F1 with trust, before → after | without trust |
|---|---|---|---|---|
| clean | 0.995 → 0.995 | no findings | 0.726 → 0.726 | 0.723 |
| ft20 | 0.995 → 0.995 | no findings | 0.726 → 0.729 | 0.721 |
| ic20 | 0.994 → **0.953** | 39 of 107, all right, as before | 0.723 → 0.722 | 0.722 |
| offsets | 0.995 → 0.995 | no findings | 0.691 → 0.692 | 0.685 |

![Trust in the addresses of self reports during ic20, before and after](plots/identity.png)

- **No judgment was wrong against the truth after the fix, but one,** in 47 judgments over the
  four runs (ft20: one optical answer judged wrong that was right). Before, 6 of 39 were wrong on
  clean data, 9 of 32 with false types and 6 of 23 with offsets.
- **Far fewer answers are judged:** 13 instead of 39 on clean data. Most things in the images are
  parked, so radar's moving-target pieces rarely have them; a thing is paired only when nothing
  else is near enough to be it; and an image is held against senders only where their word on
  their kind is trusted. The answers judged are those that the classifier was 99.8 % sure of on
  average, against 96.6 % over all of its answers. Its mistakes are mostly pickups taken for cars
  (10 of 14 on clean data), likely among other vehicles, where a thing is seldom alone enough to
  be paired. So the estimate (0.98) is right for what was judged, and higher than the truth over
  all of its answers (0.91). The
  estimate now stays where it was when reports lie and when sensors are off, which is what the
  fix was for; with 6 to 13 judgments a run, it moves by 0.1 with one judgment.
- **With fewer than 20 judgments, the fusion uses the classifier as it is.** Its probabilities are
  softened only after 20 judgments that show it overconfident. In 4 hours the new checks do not
  reach that, so the *classifiers* scenario (overconfident and often wrong) was not run again; it
  would likely not be caught in 4 hours now.
- **A change of address now stays in the trust of the feed.** It is found in 36 % of cases, as
  before; where it is found, both addresses stay doubted at 0.9 or more for the rest of the run.
  The identity trust of the feed falls from 0.98 to 0.92 in the first hour of changes and comes
  back to 0.95 as more honest senders are counted, not because the liars are believed again.
- **Nothing else moved beyond noise.** Fused F1 changed by −0.001 to +0.002, the findings of
  false positions, false types and changed addresses are the same, and there are no new false
  alarms on clean data. Without trust nothing changes, since the checks are then off.

## Classifiers and sensor offsets

| Scenario | Classifier | Says it is right | Estimated right | Truly right | Judged |
|---|---|---|---|---|---|
| clean | image, optical | 0.97 | 0.88 | 0.91 | 32 |
| classifiers | image, optical | 0.96 | 0.67 | 0.61 | 32 |
| everything | image, optical | 0.98 | 0.78 | 0.76 | 17 |

The checks see through an overconfident classifier: it says 96 % and they estimate 67 %, against
61 % in truth. The radar-imaging classifier was judged only 4 to 7 times in 4 hours, too few to
say anything.

**Offsets are found.** The signals localisers' 900 m east and 600 m south came out within 70 m,
from 270 to 470 judged claims each. With that taken out, 73 % of the signals that the fusion
attached went to the right entity (673 of 924), against 54 % without trust (388 of 714) and 84 %
on clean data. Of the 16 radar sensors with offsets of 55 to 225 m, 10 were estimated within
40 m and all but one within 65 m; one was 120 m off. These are offsets between radar sensors:
radar as a whole is the reference. No imagery offset was estimated in 4 hours.

## Tracking with bad data

![Identity F1 as lying grows](plots/shares.png)

![Identity F1 when feeds are missing or damaged](plots/damage.png)

*Identity F1 scores how well detections of one thing share one identity (0 to 1). The tracker
alone is the stand-in tracker of this repository, which knows only place and speed.*

| Scenario | Tracker alone | Fused, without trust | with trust |
|---|---|---|---|
| clean | 0.583 | 0.723 | 0.726 |
| all05 | 0.583 | 0.715 | 0.723 |
| all20 | 0.583 | 0.698 | 0.708 |
| ci20, copied addresses | 0.583 | 0.708 | **0.725** |
| fp20, false positions | 0.583 | 0.714 | 0.715 |
| offsets | 0.579 | 0.685 | 0.691 |
| everything | 0.575 | 0.695 | 0.700 |
| no self reports | 0.583 | | 0.669 |
| radar alone | 0.583 | | 0.669 |
| gaps | 0.578 | | 0.696 |

- **Lies cost little, because the fusion never joined by claim against radar.** Even at 20 % of
  each kind, without trust, F1 is 0.698 against 0.723 clean. Trust brings it to 0.708. The place
  is known (within 500 m, 2 km in the air) 56.9 % of the time without trust and 58.6 % with it,
  against 60.7 % clean.
- **Copied addresses hurt most and trust repairs all of it.** Without trust, two things with one
  address are joined, and F1 falls to 0.708. With trust it stays at 0.725.
- **False positions are not repaired.** F1 is 0.714 and 0.715. Half the liars are never found,
  and the others are found 1.6 hours (median) after their first false report.
- **Self reports carry most of what the late feeds add in 4 hours.** Without them F1 is 0.669,
  the same as radar alone. Without signals, or without imagery, it is 0.723. In 4 hours only 26
  images and about 4,000 signals came in.
- **Sensor offsets cost the most of any damage** (0.685). They move radar itself, and the tracker
  alone drops too (0.579).
- **Differences up to about 0.006 are noise.** Trust moves F1 by that much where it should make
  no difference: +0.003 on clean data, -0.006 with 1 % liars, -0.005 with overconfident
  classifiers. Its gains of 0.008 and 0.010 at 5 and 20 % liars are just above that; the 0.017
  with copied addresses is clearly not noise.

## Late feeds

![What was known of each moment, as late feeds get later](plots/delays.png)

*"Known" means a track or entity within 500 m of the truth (2 km in the air) at that moment, as
believed now, 10 minutes later, 30 minutes later or an hour later. Right: things for which no
self report came in during the run. With later feeds more of them count, because their reports
never arrive. That, not better tracking, lifts the 8-times line.*

| Late feeds | Known now | after 10 min | 30 min | 1 h | Fused F1 at the end |
|---|---|---|---|---|---|
| at once | 35.3 % | 52.2 % | 54.1 % | 53.9 % | 0.730 |
| as simulated | 32.2 % | 46.4 % | 52.3 % | 53.5 % | 0.726 |
| 3 times later | 30.8 % | 42.4 % | 49.0 % | 52.7 % | 0.718 |
| 8 times later | 30.5 % | 40.6 % | 43.1 % | 48.0 % | 0.710 |
| radar 30 to 90 s later | 28.5 % | 46.3 % | 52.1 % | 52.9 % | 0.715 |
| tracker alone | 31.5 % | 33.7 % | 31.1 % | 30.6 % | 0.583 |

- **The present is mostly radar's.** Even arriving at once, late feeds add only 4 points to what
  is known now (31.5 to 35.3 %). Their value is in the past, which they fill in within 10 to 30
  minutes.
- **Delay is a matter of when, not whether,** as long as the files arrive. At 8 times later, no
  signals and 3 of 26 images arrived within the 4 hours, and that is most of the loss shown.
- **Late, out-of-order radar** costs 4 points of the present (32.2 to 28.5 %), and little after
  10 minutes. The fusion keeps the order of collection, not of arrival.

## How often radar must look

![Tracking quality against revisit time](plots/revisit.png)

*One notional radar looks at every place in a box over south Cyprus (32.4 to 34.6 E, 34.2 to
35.4 N) every N seconds, with errors, detection probability and blind speeds as computed for the
satellites. No real sensor does this over a large area. Seed 4, 2 hours: 47 vehicles, 27 ships
and 42 aircraft that moved there. The stand-in tracker alone is scored, against the truth every 2
s. "Held" means a track whose latest point is at most 3 looks old (at least 30 s) and mostly of
the thing. Near: within 100 m (ground), 200 m (sea), 500 m (air). A swap is a track that goes
on with another thing for 3 looks in a row.*

| Seconds between looks | 1 | 2 | 5 | 10 | 20 | 30 | 60 | 120 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| Ground, held | 98 % | 97 % | 96 % | 95 % | 95 % | 94 % | 91 % | 86 % | 60 % |
| Ground, within 100 m | 94 % | 92 % | 90 % | 82 % | 72 % | 62 % | 44 % | 26 % | 6 % |
| Ground, median error | 17 m | 22 m | 29 m | 38 m | 52 m | 70 m | 113 m | 255 m | 2 km |
| Sea, within 200 m | 97 % | 96 % | 96 % | 94 % | 96 % | 97 % | 97 % | 95 % | 82 % |
| Air, held | 90 % | 88 % | 86 % | 83 % | 84 % | 82 % | 76 % | 65 % | 27 % |
| Air, within 500 m | 84 % | 83 % | 80 % | 76 % | 72 % | 68 % | 55 % | 34 % | 11 % |
| Air, median error | 37 m | 47 m | 62 m | 76 m | 109 m | 121 m | 182 m | 370 m | 692 m |
| Swaps per hour held, ground / sea / air | 0.9 / 0.6 / 1.6 | 0.6 / 0.4 / 1.8 | 0.9 / 0.4 / 1.5 | 0.7 / 0.3 / 0.9 | 0.9 / 0.2 / 2.1 | 0.8 / 0.2 / 1.5 | 0.8 / 0.3 / 1.0 | 0.9 / 0.2 / 1.2 | 0.6 / 0.2 / 0.0 |
| False tracks per hour | 44.5 | 8.0 | 2.0 | 0.5 | 0.5 | 0 | 0 | 0 | 0 |
| Seconds to a first track, median (range over ground, sea, air) | 8 | 9–10 | 15–17 | 18–25 | 31–46 | 38–65 | 89–105 | 133–241 | 374–494 |

- **Vehicles need the fastest looks.** They turn and stop, and between looks the error grows
  with the time. The median error nearly doubles from 10 s to 30 s (38 to 70 m), and grows by
  half again by 60 s (113 m).
- **Ships are held at any of these rates.** They move slowly and straight.
- **Aircraft are held less well at every rate** (90 % at 1 s, 76 % at 60 s).
- **Swaps do not fall with faster looks.** They stay between 0.2 and 2 per hour held across the
  range. They likely come from things close together, which a tracker that knows only place and
  speed cannot tell apart however often it looks. Features (RCS, HRR) are what would help there.
- **Very fast looks hurt this tracker.** At 1 s, false alarms that happen to line up become 44
  false tracks an hour. Also, many changes of track are back to a track that held the thing
  before (dotted lines): two tracks on one thing taking turns. This tracker's start and
  confirmation rules were made for looks minutes apart. A real tracker for fast revisit would be
  tuned for it, so read the left end of the changes and false-track lines as this tracker's
  limit, not radar's.
- **A first check on another seed agrees.** The same study over 30 minutes with seed 3 (31
  vehicles, 23 ships, 17 aircraft) gives the same shape: ground within 100 m 92 % at 1 s, 83 % at
  10 s, 63 % at 30 s, 45 % at 60 s.

## What this does not show

- **One run of 4 hours, one seed.** Learning that takes days is not seen. Differences of up to
  about 0.006 F1 are within noise.
- **Trust carried from one run to the next** was not studied. Every scenario starts fresh. The
  marks of changed addresses are kept in the saved trust, which a test checks.
- **The rule that a sender which ever stated another kind is no reference** works so well here
  because the simulator's liars begin to lie after the first hour: 125 of 160 with false types
  state their true kind first. A liar that lies from its first report is caught only by radar.
- **The tracker is the stand-in.** The fusion works beside any tracker that lists its detections.
  The revisit numbers are for this tracker, and a real one would differ most at fast revisit.
- **The lies are the simulator's four kinds,** told by entities chosen at random. A liar who
  knows the checks, for example one that moves its false place slowly, was not tried.
- **The persistent radar is notional,** and the area is small: 116 things in the 2-hour run.

## Next steps

1. **Judge more of the classifier's words,** without judging them worse: take radar pieces that
   end where a thing is parked (it drove there and stopped) as references, and give the fusion the
   measured shift of each image, not only the checks.
2. **Find more changes of address.** Only those linked by one radar track or a rare hull are
   found (36 %). A change while nothing tracks the thing looks like a new sender.
3. **Estimate imagery offsets** from more images, or over a longer run.
4. **Run the study over 24 hours and three seeds** to tighten the small differences, and once
   more starting from saved trust.
5. **With your tracker:** run `fusion eval` on its output for the same scenarios. The scripts take
   any tracker that writes `feed.TrackPoint` files with their detections.

## Run it again

With the simulator and fusion tool built, and an S3 server named by the usual environment (see
`.env.dev`):

```sh
(cd ../multi-int-sim && go build -o /tmp/sim ./cmd/sim) && go build -o /tmp/fusion ./cmd/fusion
scripts/studies/robustness.py --sim /tmp/sim --fusion /tmp/fusion --work /tmp/study --jobs 3
scripts/studies/revisit.py --sim /tmp/sim --fusion /tmp/fusion --work /tmp/revisit --duration 2h --seed 4
cp /tmp/study/results/*.json /tmp/study/scenarios.json docs/studies/results/robustness/
cp /tmp/revisit/*.json docs/studies/results/revisit/
scripts/studies/plots.py --robustness docs/studies/results/robustness \
    --revisit docs/studies/results/revisit --revisit-check docs/studies/results/revisit-30m \
    --out docs/studies/plots > tables.md
```

On a 4-core machine the robustness study took 80 minutes and the revisit study 35. Both go on
where they stopped. `STUDY_S3_DATA` names the bucket's folder, if it is on the same machine, so
that runs are deleted once recorded.

The section on the two fixed faults compares two folders of results, of the first version of the
checks and of this one, on the scenarios clean, ft20, ic20 and offsets:

```sh
scripts/studies/robustness.py --sim /tmp/sim --fusion /tmp/fusion --work /tmp/fixed --jobs 1 \
    --only clean,ft20,ic20,offsets
scripts/studies/fixes.py --before <results of the first version> --after /tmp/fixed/results \
    --out docs/studies/plots
```

The other tables and figures of this report are of the first version.

## Tables

What `plots.py` prints, from the results in [results/](results/).

### Findings

| Scenario | Kind | Liars | Found | Findings | Right | Hours to find |
|---|---|---|---|---|---|---|
| clean | false positions | 0 | 0 | 2 | 0 | 0.0 |
| clean | false types | 0 | 0 | 2 | 0 | 0.0 |
| fp05 | false positions | 42 | 20 | 23 | 20 | 1.3 |
| fp05 | false types | 0 | 0 | 2 | 0 | 0.0 |
| fp20 | false positions | 175 | 81 | 83 | 81 | 1.6 |
| fp20 | false types | 0 | 0 | 2 | 0 | 0.0 |
| ci05 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| ci05 | copied addresses | 45 | 43 | 49 | 49 | 0.9 |
| ci05 | changed addresses | 0 | 0 | 4 | 4 | 0.0 |
| ci05 | false types | 0 | 0 | 2 | 0 | 0.0 |
| ci20 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| ci20 | copied addresses | 162 | 153 | 164 | 164 | 0.6 |
| ci20 | changed addresses | 0 | 0 | 16 | 16 | 0.0 |
| ci20 | false types | 0 | 0 | 2 | 0 | 0.0 |
| ic05 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| ic05 | changed addresses | 19 | 6 | 6 | 6 | 0.4 |
| ic05 | false types | 0 | 0 | 2 | 0 | 0.0 |
| ic20 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| ic20 | changed addresses | 107 | 39 | 39 | 39 | 0.4 |
| ic20 | false types | 0 | 0 | 2 | 0 | 0.0 |
| ft05 | false positions | 0 | 0 | 2 | 0 | 0.0 |
| ft05 | false types | 51 | 26 | 39 | 29 | 0.7 |
| ft20 | false positions | 0 | 0 | 6 | 0 | 0.0 |
| ft20 | false types | 160 | 97 | 114 | 104 | 0.4 |
| all01 | false positions | 11 | 5 | 8 | 5 | 1.4 |
| all01 | copied addresses | 8 | 7 | 10 | 10 | 0.9 |
| all01 | changed addresses | 9 | 4 | 4 | 4 | 0.4 |
| all01 | false types | 12 | 2 | 5 | 2 | 0.1 |
| all05 | false positions | 42 | 21 | 23 | 21 | 1.3 |
| all05 | copied addresses | 45 | 44 | 52 | 52 | 0.8 |
| all05 | changed addresses | 18 | 6 | 9 | 9 | 0.4 |
| all05 | false types | 51 | 25 | 37 | 28 | 0.7 |
| all20 | false positions | 175 | 85 | 81 | 78 | 1.6 |
| all20 | copied addresses | 162 | 154 | 164 | 164 | 0.6 |
| all20 | changed addresses | 91 | 29 | 38 | 38 | 0.4 |
| all20 | false types | 160 | 85 | 100 | 91 | 0.4 |
| classifiers | false positions | 0 | 0 | 2 | 0 | 0.0 |
| classifiers | false types | 0 | 0 | 2 | 0 | 0.0 |
| offsets | false positions | 0 | 0 | 2 | 0 | 0.0 |
| offsets | false types | 0 | 0 | 4 | 0 | 0.0 |
| everything | false positions | 76 | 39 | 40 | 39 | 1.8 |
| everything | copied addresses | 40 | 36 | 38 | 38 | 1.3 |
| everything | changed addresses | 42 | 11 | 16 | 15 | 0.5 |
| everything | false types | 112 | 58 | 70 | 64 | 0.5 |
| lat-none | false positions | 0 | 0 | 4 | 0 | 0.0 |
| lat-none | false types | 0 | 0 | 2 | 0 | 0.0 |
| lat-x3 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| lat-x3 | changed addresses | 0 | 0 | 1 | 0 | 0.0 |
| lat-x3 | false types | 0 | 0 | 2 | 0 | 0.0 |
| lat-x8 | false positions | 0 | 0 | 1 | 0 | 0.0 |
| lat-x8 | copied addresses | 0 | 0 | 1 | 0 | 0.0 |
| lat-x8 | changed addresses | 0 | 0 | 4 | 0 | 0.0 |
| lat-x8 | false types | 0 | 0 | 3 | 0 | 0.0 |
| radar-late | false positions | 0 | 0 | 1 | 0 | 0.0 |
| radar-late | false types | 0 | 0 | 3 | 0 | 0.0 |
| no-signals | false positions | 0 | 0 | 2 | 0 | 0.0 |
| no-signals | false types | 0 | 0 | 2 | 0 | 0.0 |
| no-imagery | false positions | 0 | 0 | 2 | 0 | 0.0 |
| no-imagery | false types | 0 | 0 | 2 | 0 | 0.0 |
| gaps | false positions | 0 | 0 | 1 | 0 | 0.0 |
| gaps | false types | 0 | 0 | 1 | 0 | 0.0 |

### Scores

| Scenario | What was done | Tracker F1 | Fused F1 without trust | with trust | Purity without | with |
|---|---|---|---|---|---|---|
| clean | nothing made worse | 0.583 | 0.723 | 0.726 | 0.910 | 0.911 |
| fp05 | false_position 5% | 0.583 | 0.722 | 0.723 | 0.909 | 0.910 |
| fp20 | false_position 20% | 0.583 | 0.714 | 0.715 | 0.908 | 0.909 |
| ci05 | copied_id 5% | 0.583 | 0.719 | 0.724 | 0.911 | 0.911 |
| ci20 | copied_id 20% | 0.583 | 0.708 | 0.725 | 0.910 | 0.912 |
| ic05 | id_change 5% | 0.583 | 0.725 | 0.722 | 0.911 | 0.911 |
| ic20 | id_change 20% | 0.583 | 0.722 | 0.723 | 0.908 | 0.910 |
| ft05 | false_type 5% | 0.583 | 0.724 | 0.727 | 0.912 | 0.912 |
| ft20 | false_type 20% | 0.583 | 0.721 | 0.726 | 0.910 | 0.911 |
| all01 | all four kinds 1% each | 0.583 | 0.728 | 0.722 | 0.912 | 0.911 |
| all05 | all four kinds 5% each | 0.583 | 0.715 | 0.723 | 0.910 | 0.909 |
| all20 | all four kinds 20% each | 0.583 | 0.698 | 0.708 | 0.906 | 0.906 |
| classifiers | classifiers sure and wrong | 0.583 | 0.727 | 0.722 | 0.911 | 0.909 |
| offsets | sensors off by a constant | 0.579 | 0.685 | 0.691 | 0.903 | 0.906 |
| everything | all of it at once | 0.575 | 0.695 | 0.700 | 0.899 | 0.901 |
| lat-none | late feeds arrive at once | 0.583 | – | 0.730 | – | 0.916 |
| lat-x3 | late feeds 3 times later | 0.583 | – | 0.718 | – | 0.909 |
| lat-x8 | late feeds 8 times later | 0.583 | – | 0.710 | – | 0.900 |
| radar-late | radar 30 to 90 s later, out of order | 0.578 | – | 0.715 | – | 0.908 |
| no-reports | no self reports | 0.583 | – | 0.669 | – | 0.899 |
| no-signals | no signals | 0.583 | – | 0.723 | – | 0.909 |
| no-imagery | no imagery or classifier | 0.583 | – | 0.723 | – | 0.908 |
| radar-only | radar alone | 0.583 | – | 0.669 | – | 0.900 |
| gaps | a fifth of radar lost, an hour without reports and signals | 0.578 | – | 0.696 | – | 0.906 |

### Trust

| Scenario | mti position | self_reports position | self_reports identity | self_reports class | classification class | signals class |
|---|---|---|---|---|---|---|
| clean | 0.990 | 0.958 | 0.995 | 0.983 | 0.866 | 1.000 |
| fp05 | 0.990 | 0.918 | 0.995 | 0.984 | 0.866 | 1.000 |
| fp20 | 0.990 | 0.801 | 0.995 | 0.982 | 0.859 | 1.000 |
| ci05 | 0.990 | 0.959 | 0.933 | 0.983 | 0.866 | 1.000 |
| ci20 | 0.990 | 0.961 | 0.775 | 0.983 | 0.866 | 1.000 |
| ic05 | 0.990 | 0.958 | 0.995 | 0.983 | 0.866 | 1.000 |
| ic20 | 0.990 | 0.958 | 0.994 | 0.984 | 0.866 | 1.000 |
| ft05 | 0.990 | 0.954 | 0.995 | 0.933 | 0.866 | 1.000 |
| ft20 | 0.990 | 0.943 | 0.995 | 0.807 | 0.774 | 1.000 |
| all01 | 0.990 | 0.946 | 0.986 | 0.975 | 0.866 | 1.000 |
| all05 | 0.990 | 0.917 | 0.929 | 0.935 | 0.866 | 1.000 |
| all20 | 0.990 | 0.811 | 0.780 | 0.831 | 0.759 | 1.000 |
| classifiers | 0.990 | 0.958 | 0.995 | 0.983 | 0.651 | 0.961 |
| offsets | 0.990 | 0.957 | 0.995 | 0.981 | 0.743 | 1.000 |
| everything | 0.990 | 0.877 | 0.957 | 0.874 | 0.817 | 0.954 |
| lat-none | 0.990 | 0.948 | 0.995 | 0.983 | 0.866 | 1.000 |
| lat-x3 | 0.990 | 0.960 | 0.995 | 0.982 | 0.900 | 1.000 |
| lat-x8 | 0.990 | 0.976 | 0.994 | 0.980 | 0.900 | 0.900 |
| radar-late | 0.990 | 0.956 | 0.995 | 0.983 | 0.866 | 1.000 |
| no-reports | 0.990 | 0.950 | 0.950 | 0.950 | 0.900 | 1.000 |
| no-signals | 0.990 | 0.958 | 0.995 | 0.983 | 0.866 | 0.900 |
| no-imagery | 0.990 | 0.958 | 0.995 | 0.983 | 0.900 | 1.000 |
| radar-only | 0.990 | 0.950 | 0.950 | 0.950 | 0.900 | 0.900 |
| gaps | 0.990 | 0.938 | 0.994 | 0.989 | 0.856 | 1.000 |

### Classifiers

| Scenario | Classifier | Says | Estimated right | Truly right | Judged |
|---|---|---|---|---|---|
| clean | classification/ATR-OPTICAL | 0.97 | 0.88 | 0.91 | 32 |
| clean | classification/ATR-SAR | 0.79 | 0.53 | 0.95 | 7 |
| clean | signals/SIGLOC-A-02 | 0.87 | 0.99 | – | 300 |
| clean | signals/SIGQUAD-A-02 | 0.90 | 0.98 | – | 300 |
| classifiers | classification/ATR-OPTICAL | 0.96 | 0.67 | 0.61 | 32 |
| classifiers | classification/ATR-SAR | 0.96 | 0.42 | 0.61 | 7 |
| classifiers | signals/SIGLOC-A-02 | 0.88 | 0.87 | – | 300 |
| classifiers | signals/SIGQUAD-A-02 | 0.90 | 0.83 | – | 300 |
| classifiers | signals/SIGQUAD-B-02 | 0.86 | 0.60 | – | 1 |
| everything | classification/ATR-OPTICAL | 0.98 | 0.78 | 0.76 | 17 |
| everything | classification/ATR-SAR | 0.95 | 0.47 | 0.77 | 4 |
| everything | signals/SIGLOC-A-02 | 0.88 | 0.87 | – | 300 |
| everything | signals/SIGQUAD-A-02 | 0.90 | 0.82 | – | 260 |
| everything | signals/SIGQUAD-B-02 | 0.86 | 0.60 | – | 1 |

### Offsets

| Scenario | Feed | Sensor | True east, north m | Estimated m | ± m | Judged | Applied |
|---|---|---|---|---|---|---|---|
| offsets | mti | MTI-09 | 52, -146 | 76, -144 | 15 | 625 | yes |
| offsets | mti | MTI-10 | -35, 44 | -14, 32 | 13 | 918 | no |
| offsets | mti | MTI-11 | -119, 56 | -109, 64 | 13 | 813 | yes |
| offsets | mti | MTI-13 | 54, -207 | 51, -172 | 15 | 1306 | yes |
| offsets | mti | MTI-14 | 178, 5 | 164, 16 | 13 | 1254 | yes |
| offsets | mti | MTI-15 | -105, 158 | -70, 130 | 12 | 1230 | yes |
| offsets | mti | MTI-16 | 94, -204 | 60, -87 | 14 | 1083 | yes |
| offsets | mti | MTI-18 | -24, 159 | -1, 130 | 11 | 1469 | yes |
| offsets | mti | MTI-19 | 115, -47 | 64, -10 | 13 | 1193 | yes |
| offsets | mti | MTI-20 | -62, 37 | -41, 40 | 13 | 1185 | yes |
| offsets | mti | MTI-22 | -102, -83 | -64, -37 | 12 | 1326 | yes |
| offsets | mti | MTI-23 | -122, -10 | -67, 5 | 17 | 859 | yes |
| offsets | mti | MTI-24 | -53, 39 | -55, 22 | 14 | 1143 | yes |
| offsets | mti | MTI-25 | 9, -108 | 8, -91 | 14 | 684 | yes |
| offsets | mti | MTI-26 | -70, 61 | -30, 51 | 16 | 718 | yes |
| offsets | mti | MTI-27 | 48, -129 | 68, -158 | 19 | 623 | yes |
| offsets | signals | SIGLOC-A-02 | 900, -600 | 920, -573 | 19 | 471 | yes |
| offsets | signals | SIGQUAD-A-02 | 900, -600 | 900, -542 | 16 | 314 | yes |
| everything | mti | MTI-09 | 21, -58 | 18, -43 | 17 | 531 | no |
| everything | mti | MTI-11 | -48, 22 | -31, 28 | 16 | 679 | no |
| everything | mti | MTI-13 | 22, -83 | 8, -76 | 17 | 1149 | yes |
| everything | mti | MTI-14 | 71, 2 | 90, 8 | 16 | 1067 | yes |
| everything | mti | MTI-15 | -42, 63 | -30, 68 | 14 | 1003 | yes |
| everything | mti | MTI-16 | 38, -82 | 41, -44 | 17 | 926 | yes |
| everything | mti | MTI-18 | -9, 64 | -3, 72 | 14 | 1169 | yes |
| everything | mti | MTI-19 | 46, -19 | 50, -11 | 15 | 977 | yes |
| everything | mti | MTI-22 | -41, -33 | -29, -33 | 14 | 1132 | yes |
| everything | mti | MTI-27 | 19, -52 | 1, -34 | 20 | 581 | no |
| everything | signals | SIGLOC-A-02 | 900, -600 | 956, -561 | 19 | 468 | yes |
| everything | signals | SIGQUAD-A-02 | 900, -600 | 901, -585 | 17 | 269 | yes |

### Revisit: seed 4, 2 hours

| Every | Domain | Entities | Held | Near | Median m | P90 m | Velocity m/s | Tracks each | Changes per h | of them back | Swaps per h | First after s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 s | ground | 47 | 98% | 94% within 100 m | 17 | 68 | 1.37 | 2.47 | 6.34 | 4.39 | 0.93 | 8 |
| 1 s | maritime | 27 | 97% | 97% within 200 m | 15 | 20 | 0.07 | 1.59 | 6.70 | 6.24 | 0.57 | 8 |
| 1 s | air | 42 | 90% | 84% within 500 m | 37 | 215 | 1.22 | 2.33 | 19.06 | 13.75 | 1.61 | 8 |
| 2 s | ground | 47 | 97% | 92% within 100 m | 22 | 81 | 1.55 | 2.26 | 4.55 | 2.89 | 0.59 | 9 |
| 2 s | maritime | 27 | 97% | 96% within 200 m | 15 | 20 | 0.07 | 1.52 | 4.71 | 4.31 | 0.40 | 10 |
| 2 s | air | 42 | 88% | 83% within 500 m | 47 | 215 | 1.30 | 2.43 | 16.38 | 10.56 | 1.84 | 10 |
| 5 s | ground | 47 | 96% | 90% within 100 m | 29 | 101 | 1.74 | 2.43 | 4.40 | 2.48 | 0.89 | 15 |
| 5 s | maritime | 27 | 96% | 96% within 200 m | 16 | 21 | 0.08 | 1.44 | 0.64 | 0.29 | 0.38 | 16 |
| 5 s | air | 42 | 86% | 80% within 500 m | 62 | 244 | 1.50 | 1.90 | 7.88 | 4.09 | 1.50 | 17 |
| 10 s | ground | 47 | 95% | 82% within 100 m | 38 | 139 | 2.00 | 2.45 | 3.51 | 1.54 | 0.72 | 19 |
| 10 s | maritime | 27 | 94% | 94% within 200 m | 16 | 23 | 0.08 | 1.33 | 0.53 | 0.27 | 0.30 | 18 |
| 10 s | air | 42 | 83% | 76% within 500 m | 76 | 261 | 1.66 | 2.24 | 10.24 | 4.86 | 0.93 | 25 |
| 20 s | ground | 47 | 95% | 72% within 100 m | 52 | 203 | 2.36 | 2.51 | 3.23 | 1.17 | 0.90 | 38 |
| 20 s | maritime | 27 | 96% | 96% within 200 m | 17 | 26 | 0.09 | 1.41 | 0.58 | 0.26 | 0.20 | 31 |
| 20 s | air | 42 | 84% | 72% within 500 m | 109 | 434 | 1.86 | 2.19 | 9.91 | 4.80 | 2.14 | 46 |
| 30 s | ground | 47 | 94% | 62% within 100 m | 70 | 315 | 2.80 | 2.77 | 4.89 | 2.46 | 0.82 | 39 |
| 30 s | maritime | 27 | 97% | 97% within 200 m | 18 | 30 | 0.10 | 1.37 | 0.52 | 0.23 | 0.20 | 38 |
| 30 s | air | 42 | 82% | 68% within 500 m | 121 | 531 | 2.03 | 2.10 | 8.13 | 3.33 | 1.46 | 65 |
| 60 s | ground | 47 | 91% | 44% within 100 m | 113 | 1109 | 3.84 | 3.09 | 5.55 | 2.59 | 0.75 | 89 |
| 60 s | maritime | 27 | 98% | 97% within 200 m | 20 | 41 | 0.10 | 1.56 | 0.65 | 0.23 | 0.31 | 90 |
| 60 s | air | 42 | 76% | 55% within 500 m | 182 | 2204 | 2.90 | 1.95 | 7.04 | 2.79 | 1.01 | 105 |
| 120 s | ground | 47 | 86% | 26% within 100 m | 255 | 4329 | 6.66 | 3.40 | 5.79 | 2.50 | 0.86 | 241 |
| 120 s | maritime | 27 | 98% | 95% within 200 m | 24 | 62 | 0.11 | 1.37 | 0.48 | 0.20 | 0.23 | 133 |
| 120 s | air | 42 | 65% | 34% within 500 m | 370 | 16375 | 6.65 | 1.63 | 5.36 | 2.22 | 1.18 | 207 |
| 300 s | ground | 46 | 60% | 6% within 100 m | 2037 | 12224 | 13.66 | 2.50 | 3.03 | 0.55 | 0.55 | 494 |
| 300 s | maritime | 27 | 92% | 82% within 200 m | 30 | 218 | 0.11 | 1.41 | 0.67 | 0.33 | 0.15 | 420 |
| 300 s | air | 40 | 27% | 11% within 500 m | 692 | 12833 | 7.07 | 1.30 | 2.21 | 0.32 | 0.00 | 374 |

| Every | Detections | Tracks | False tracks per h | Detections mixed in |
|---|---|---|---|---|
| 1 s | 480137 | 288 | 44.5 | 10.6% |
| 2 s | 240178 | 215 | 8.0 | 8.6% |
| 5 s | 96215 | 188 | 2.0 | 9.5% |
| 10 s | 47976 | 196 | 0.5 | 10.3% |
| 20 s | 23898 | 188 | 0.5 | 11.2% |
| 30 s | 16045 | 191 | 0.0 | 9.8% |
| 60 s | 7979 | 206 | 0.0 | 7.6% |
| 120 s | 4031 | 187 | 0.0 | 9.2% |
| 300 s | 1586 | 116 | 0.0 | 10.1% |

### Revisit, the check: seed 3, 30 minutes

| Every | Domain | Entities | Held | Near | Median m | P90 m | Velocity m/s | Tracks each | Changes per h | of them back | Swaps per h | First after s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 s | ground | 31 | 96% | 92% within 100 m | 18 | 78 | 1.40 | 1.29 | 5.16 | 4.00 | 1.16 | 8 |
| 1 s | maritime | 23 | 99% | 99% within 200 m | 14 | 19 | 0.07 | 1.22 | 2.97 | 2.40 | 0.11 | 8 |
| 1 s | air | 17 | 96% | 79% within 500 m | 44 | 746 | 1.31 | 1.94 | 22.00 | 16.13 | 1.83 | 8 |
| 2 s | ground | 31 | 95% | 91% within 100 m | 22 | 80 | 1.50 | 1.48 | 3.79 | 1.83 | 0.91 | 11 |
| 2 s | maritime | 23 | 99% | 99% within 200 m | 14 | 20 | 0.08 | 1.17 | 2.76 | 2.30 | 0.11 | 10 |
| 2 s | air | 17 | 94% | 76% within 500 m | 59 | 745 | 1.46 | 1.88 | 20.88 | 15.29 | 3.36 | 10 |
| 5 s | ground | 31 | 94% | 88% within 100 m | 29 | 106 | 1.70 | 1.47 | 3.57 | 1.72 | 1.06 | 17 |
| 5 s | maritime | 23 | 98% | 98% within 200 m | 15 | 22 | 0.08 | 1.09 | 0.35 | 0.12 | 0.00 | 16 |
| 5 s | air | 17 | 89% | 73% within 500 m | 84 | 747 | 1.59 | 1.88 | 14.14 | 8.25 | 1.57 | 16 |
| 10 s | ground | 31 | 92% | 83% within 100 m | 39 | 136 | 2.00 | 1.37 | 2.70 | 1.21 | 0.67 | 26 |
| 10 s | maritime | 23 | 97% | 97% within 200 m | 16 | 24 | 0.09 | 1.09 | 0.35 | 0.12 | 0.00 | 25 |
| 10 s | air | 17 | 84% | 70% within 500 m | 108 | 743 | 1.66 | 1.47 | 6.65 | 3.32 | 0.83 | 25 |
| 20 s | ground | 31 | 92% | 72% within 100 m | 52 | 218 | 2.31 | 1.47 | 2.70 | 0.81 | 0.54 | 46 |
| 20 s | maritime | 23 | 98% | 98% within 200 m | 17 | 29 | 0.09 | 1.09 | 0.35 | 0.12 | 0.00 | 47 |
| 20 s | air | 17 | 84% | 65% within 500 m | 132 | 757 | 1.75 | 1.65 | 8.77 | 4.18 | 0.84 | 46 |
| 30 s | ground | 31 | 91% | 63% within 100 m | 70 | 304 | 2.59 | 1.67 | 3.83 | 1.09 | 0.96 | 65 |
| 30 s | maritime | 23 | 99% | 99% within 200 m | 18 | 34 | 0.09 | 1.09 | 0.34 | 0.11 | 0.00 | 65 |
| 30 s | air | 17 | 81% | 60% within 500 m | 137 | 764 | 1.98 | 1.62 | 7.80 | 3.47 | 0.87 | 65 |
| 60 s | ground | 30 | 88% | 45% within 100 m | 119 | 1378 | 4.04 | 1.59 | 4.83 | 2.42 | 0.71 | 124 |
| 60 s | maritime | 23 | 100% | 98% within 200 m | 19 | 42 | 0.11 | 1.09 | 0.34 | 0.11 | 0.00 | 91 |
| 60 s | air | 17 | 75% | 54% within 500 m | 187 | 1133 | 2.17 | 1.38 | 3.75 | 0.94 | 0.47 | 91 |
| 120 s | ground | 30 | 81% | 25% within 100 m | 259 | 3027 | 6.63 | 1.54 | 4.18 | 1.86 | 0.77 | 238 |
| 120 s | maritime | 23 | 98% | 94% within 200 m | 22 | 61 | 0.11 | 1.04 | 0.12 | 0.00 | 0.00 | 133 |
| 120 s | air | 17 | 47% | 34% within 500 m | 225 | 5360 | 2.22 | 1.14 | 2.96 | 1.48 | 0.74 | 207 |
| 300 s | ground | 29 | 41% | 6% within 100 m | 866 | 8711 | 10.93 | 1.24 | 1.53 | 0.31 | 0.61 | 507 |
| 300 s | maritime | 23 | 80% | 72% within 200 m | 30 | 167 | 0.12 | 1.00 | 0.00 | 0.00 | 0.00 | 311 |
| 300 s | air | 16 | 16% | 8% within 500 m | 511 | 14973 | 8.46 | 1.14 | 2.16 | 0.00 | 0.00 | 312 |

| Every | Detections | Tracks | False tracks per h | Detections mixed in |
|---|---|---|---|---|
| 1 s | 131001 | 128 | 28.0 | 3.0% |
| 2 s | 65496 | 107 | 2.0 | 4.0% |
| 5 s | 26176 | 104 | 0.0 | 4.2% |
| 10 s | 13067 | 93 | 0.0 | 4.7% |
| 20 s | 6582 | 99 | 0.0 | 1.7% |
| 30 s | 4358 | 94 | 0.0 | 2.5% |
| 60 s | 2200 | 83 | 0.0 | 2.6% |
| 120 s | 1105 | 76 | 0.0 | 4.4% |
| 300 s | 442 | 49 | 0.0 | 3.8% |
