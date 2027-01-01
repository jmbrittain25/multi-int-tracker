# The library of radar signatures

*First version. All numbers are from simulated data. Taught on the base run (seed 3),
measured on the test run (seed 7), which nothing was learned from.*

The library says what each class looks like to radar: for each class, side (every 5°
from the nose to the tail), elevation (every 15°) and bandwidth, the mean and spread of
its RCS and how its reflection spreads along the line of sight. Every radar look becomes
evidence of class and size through it, in the fusion and in a tracker that uses
features. **The fusion owns it.** A tracker loads the same file and asks through
`feedtracker.Features`; it holds no knowledge of classes of its own.

## The answer in short

**The results with the simulator's own library were optimistic for class and size, and
hardly for identities.** On the test run, the same fusion behind the same tracker keeps
identities almost as well with an honest library (identity F1 0.809 against 0.812), but the
class is right for 83 % of detections instead of 96 %, and the length is off by 11 % instead
of 6 %. So every class and length result in [REPORT.md](REPORT.md) is too good by about that
much; its identity results stand.

The honest library starts from physics and textbook values only and is then taught by the
entities of one simulated day that report what they are, as the running system would be.
It is now the default (`taught`). Teaching it brings less than hoped: from 80 % to 83 % of
classes right, and a length error from 18 % to 11 %. The reasons are below, and the fix is
the first of the next steps.

![Three libraries](plots/library-optimism.png)

## The file

One file, the same wherever it is used, that a C++ process can read in a few lines:

```
fusion-library 1\n
{"format":1,"id":"fa2c742654ea","parent":"70815eac6a85","origin":"taught","looks":43227,...}\n
pages: little-endian float32
```

- The header is one line of JSON (`fusion.LibraryInfo`): the **ID**, its parent, where it
  comes from (`generic`, `catalogue`, `taught`, `wrong`), how many labelled looks taught it,
  the list of classes, sides, elevations, bins and bandwidths.
- Then the pages, by bandwidth, class, elevation and side. Each is mean (dBsm), spread (dB),
  looks, looks from self reports, and 48 shares of the reflection along the line of sight,
  from −0.75 to +0.75 times the size of the class on that line. 52 numbers, 208 bytes.
- **3.6 MB** for 3 bandwidths and 26 classes, **10 to 30 ms** to read and check on this
  machine (90 ms once, under heavy load), in Go. The file of the first version (gob in zstd,
  1.5 MB, 70 ms) is still read.
- **The ID is a sum (SHA-256, 12 hex digits) of the layout and the numbers.** Two processes
  with the same ID score alike; when and why a file was made is no part of it. A damaged or
  cut file is refused.

**Every output that used it names it**: `library` in the fusion's track points and entity
records (`feed.TrackPoint`, `feed.EntityRecord`), `library.json` beside `fusion.json`, and
the points of a tracker whose features came from a library. The ID is part of the sum of
learned numbers in `fusion.json`, so a restart with another library stops and asks for another
`-out`, as for other learned numbers.

## The interface for a tracker

`internal/feedtracker/features.go`, as before, with three small additions that a tracker
may use:

| | What the tracker calls | Who implements it |
|---|---|---|
| `Features.New()` | a state for a new track | the fusion (`fusion.TrackFeatures`) |
| `FeatureState.Compare`, `Take`, `Alike`, `Join`, `Say` | score a detection, take it in, compare and join two tracks, say class and length | the same |
| `Versioned.Library()` | the ID, to write into points | the same |
| `Portable.MarshalBinary`, `Receiver.Receive` | the state at a handoff to a neighbouring tracker: about 1.5 kB | the same |
| `Clone()` | a copy for each branch of an MHT | the same |
| `Tracker.Scorer` | a score from elsewhere: hints of the fusion, or a service | `fusion.HintScorer`, `Engine.Score` |

## Three libraries

| Name | Made from | Default? |
|---|---|---|
| `simulator` | 48 looks for each page from the simulator's own model of reflections (`sim looks`) | no: kept to compare with |
| `generic` | physics only, see below | no |
| `taught` | `generic`, taught by the entities of 12 hours of the base run that said what they are | yes |

**Physics only.** No part of it comes from the simulator's model:

- RCS grows with the area of the silhouette that the radar sees (a box of the class's
  published size; for aircraft half the side, 15 % of the front and 30 % of the top, since
  fuselages and wings are slender). One textbook value fixes each group (Skolnik,
  *Introduction to Radar Systems*, table 2.2): an automobile 100 m², a cabin cruiser
  10 m², a large jet airliner 40 m², averaged over the sides.
- 8 dB of spread from any side: the mean is a guess.
- The reflection lies evenly over the solid box along the line of sight, smeared by the
  resolution of the radar.

**Teaching.** The fusion matches self reports to radar. The class that the reports state
(`Stream.Stated`: from the type and length they give, not from what radar made of them)
labels the detections of the pieces joined to them. Each look goes into its page, weighted by
the share of each stated class. A page that was never taught counts for 4 looks against new
ones (physics is a guess; the simulator's library counted for 12), a taught one for 4 plus its
taught looks, up to 400, so that it keeps learning. Classes that were seen on some sides only
are moved on the others by their mean error; classes that were never seen by the mean error of
their domain, and the domains by the mean of all.

- After a replay: `fusion eval -study`, over all stored detections, as a nightly job would.
- While the service runs: a piece teaches when no more hits will come to it, with the class
  that its entity's reports state at that time. The library in use never changes during a run,
  so a run can be repeated. What was taught is kept in `library-looks.gob` every 10 minutes;
  `fusion library -from <in use> -teach <looks of one or more runs> -o next.lib` makes the
  next version. Rolling it out is a decision: every tracker process and the fusion must load the
  same one.

## How optimistic the old numbers were

The first 6 hours of the test run (seed 7), everything that the fusion uses, behind the MHT
with no features (`fusion eval -i test.zst -hours 6 -brief -tracker-kind mht -hot none
-library <name>`). The tracker alone has identity F1 0.725 in all three.

| Library | Identity F1 | Purity | Mixed identities | Class right | Length off (median) | Silent aircraft F1 | Silent, cross-domain F1 |
|---|---|---|---|---|---|---|---|
| The simulator's own model | 0.812 | 0.912 | 26.0 % | **95.5 %** | **5.6 %** | 0.516 | 0.583 |
| Physics, taught by self reports (default) | 0.809 | 0.911 | 26.8 % | **83.2 %** | **11.3 %** | 0.530 | 0.550 |
| Physics only | 0.806 | 0.907 | 29.2 % | 80.0 % | 17.7 % | 0.463 | 0.466 |

- **Identities hardly depend on the library**: motion and self reports carry them. The
  library from physics alone mixes up a little more (29 % of identities mixed against 26 %),
  and silent aircraft and cross-domain entities, which have little else, lose 0.05 to 0.12.
- **Class and length depend on it.** What the old results said of classes (96 % right) was
  the simulator recognising its own model.
- **A bad library makes the fusion doubt honest reports.** With physics only, the checks of
  the feeds trust the classes in self reports 0.61 instead of 0.98 to 0.99, because radar,
  read through a wrong library, disagrees with them. After teaching it is 0.98 again. Trust in
  the feeds should be learned after the library, or with it.
- The honest library was taught by 43,227 looks (weighted by how sure the label is) from the
  first 12 hours of the base run, in one pass after the replay (`-study`). Teaching took no
  truth.

**What teaching fixed, and what not.** Compared page by page with the simulator's library
(which is the truth here, as the simulator makes its detections with the same model), at low
elevations and all bandwidths:

| Classes | Physics only | Taught | Looks taught |
|---|---|---|---|
| Trucks, tractor-trailers, buses (report as fleets) | 11 to 13 dB too bright | −0.6 to +2.7 dB | 250 to 5,100 |
| Cars, pickups (cars never report) | 12 to 14 dB too bright | 7 to 10 dB too bright | 330 to 660 |
| Tracked and radar vehicles (never report) | 11 dB too bright | 6 dB too bright, by the mean of the domain | 0 |
| Large ships | 8 to 13 dB too dark | 4 to 5 dB too dark | 1,900 to 8,000 |
| Fishing and patrol boats, frigates | 1 to 4 dB too dark | within 2 dB | 30 to 2,800 |
| Airliners, wide-bodies | within 1 dB | within 1 dB | 430 to 1,300 |
| Small aircraft, drones, fighters (few or no reports) | 1 to 5 dB too bright | 2 to 8 dB too bright | 0 to 140 |
| Amphibious vehicles, seaplanes | 1 to 13 dB off | 14 to 20 dB off: worse | 250 to 300 |

Two faults of the teaching show here:

- **Vague labels teach the wrong classes.** A report that gives its domain but no type leaves
  all classes of the domain nearly as likely, and each of them with 5 % or more is taught. So
  cars, which never report, were taught 660 looks, which can only have come from other ground
  vehicles. Seaplanes share their type with turboprops and business jets (`Small (A2)`), and
  learned from them too. Leaving out labels whose likeliest class has less than about a third would
  stop it; it was tried and not yet measured, so it is not in.
- **A few thousand looks do not undo a prior that is 10 dB off**: each page counts for 4 looks,
  but a class's pages that saw no look move only by the mean error of the class, and that one
  is shrunk towards the domain's. More days of teaching, or a second pass that starts from
  physics again, would help.

## What is not done, and what is doubtful

- **Measured on one simulated day of 6 hours**, behind one tracker. Differences of identity F1
  below about 0.01 can be chance.
- **The weights of the fusion were learned with the simulator's library** (`learned.json`:
  how much features count, how far one profile is trusted). With the honest library they are
  likely too high. They were not learned again.
- **The simulated world is kind to teaching in one way and hard in another**: reports are rarely
  false here, but some classes never report, and cars are most of the ground traffic.
- **The service gathers looks but nothing makes the next version by itself.** `fusion library
  -teach` does, by hand or as a nightly job; a job for the cluster is not written. The looks
  of a run are kept whole in one file; a run that is split among several copies of the fusion
  (by region) keeps one file for each, and `-teach` adds them up. This was tested in code, not
  in a cluster.
- The live teaching was checked to run; how its library compares with the one taught after a
  replay was not measured. It sees fewer labels: a piece teaches when it ends, with the reports
  that have come by then.
- The textbook values are for X band, as the simulated radars are. Another band needs other
  values, and a real library should start from measured signatures where there are any.
