# The trackers

`tracker feeds` runs the multiple hypothesis tracker (MHT, `internal/mht`) by default. It stands in for the production
tracker: radar (MTI) only, kinematic, low latency, and it puts out **only its best hypothesis**. So it changes its mind
and breaks tracks into pieces with different IDs, as the production tracker does. `tracker feeds -tracker gnn` runs the
old tracker (global nearest neighbour, below). It decides at once and also reads the other feeds.

```sh
tracker feeds -in runs/demo/in -out runs/demo/out                  # the MHT
tracker feeds -tracker gnn -in runs/demo/in -out runs/demo/gnn     # the old tracker, all feeds
tracker replay -i recording.zst -hours 12 -o points.jsonl          # either, in memory, from a recording of fusion record
fusion eval -i recording.zst -hours 12 -tracker-kind mht           # the fusion behind the MHT (the default is still gnn)
python3 docs/tracker/checks/tracker.py <folder> --mind mind.json   # points.jsonl and truth/ in <folder>
```

`TRACKER_KIND=gnn` in the environment (or in compose) chooses the old tracker. The MHT's settings are flags that start
with `-mht-`. `tracker.json` names them, so a restart with other settings starts over.

## The MHT

| Step | What is done |
|---|---|
| Scans | A scan is one radar look: the detections of one dwell (`dwell`) in one search mode. A look is used 6 s after it was measured (`-mht-wait`) and 2 s after its newest detection came, so looks are taken in order of measurement. A detection that comes after its look was used is a scan of its own, with a step back in time. |
| Motion | The filter of the old tracker, lent by `internal/feedtracker/motion.go`: IMM with a calm and an agile Ornstein-Uhlenbeck model, the domain from the search mode and the coastline, and the extent of the target along the line of sight. Gate: chi-square 99.9 %. |
| Trees | Each detection that starts a track is the root of a tree. The tree's ID is the track's ID. A leaf is one history of detections. |
| Scores | Log likelihood ratio of each history against false alarms (Reid 1979, Blackman 2004). A detection adds the log of its likelihood times Pd over the density of false alarms. A new thing starts at the density of untracked things (that of the old tracker) over that of false alarms. A look that should have seen the track and did not adds log(1 - Pd), times `-mht-misses`. **By default missed looks do not count** (`-mht-misses -1`; see Settings). |
| Global hypotheses | Trees that may share a detection form a cluster. A cluster keeps its best 8 global hypotheses (`-mht-hypotheses`): at most one leaf of each tree, and no detection twice. For a new look, each hypothesis gives its children in order by Murty's k-best assignment (Cox and Hingorani 1996). The best 8 of all children are kept, if each is at least 1/10,000 as likely as the best (`-mht-ratio`). Every detection that no track takes starts a tree. |
| Decisions | What the best hypothesis says of a look is final after 3 more looks of the cluster (`-mht-depth`) or 900 s (`-mht-depth-s`), whichever comes first. Hypotheses that say otherwise go (N-scan pruning). A cluster splits when its trees no longer compete for a detection that is not final. A cluster of more than 60 trees decides at once (`-mht-max-trees`). |
| Confirmation | 3 detections, and a score of 6 against false alarms and against new things, as the old tracker asks. |
| End | As the old tracker: no detection for 20 min (air), 30 min (ground) or 3 h (sea), or too uncertain. A tentative track that ends was false and leaves the hypotheses. A confirmed one keeps its score. |
| Output | At every look, the confirmed tracks of the best hypothesis of each cluster, as `feed.TrackPoint` files. The keys, names and `tracker.json` restart are as before. At most one point every 15 s of a track, and at once on a change (below). Projections as before. No classes: the MHT is kinematic. |
| Changes of mind | When the best hypothesis changes, a track that lost detections it had named lists them in `withdrawn`. That point is written at once, before the point of the track that takes them. A confirmed track that leaves the best hypothesis gets a `dropped` point that withdraws all it named that is not final. If the tree comes back later, it has a new ID: the tree's ID with a letter (`T0000256b`). IDs are never reused. |
| Features | Off. `Config.Scorer` (as the old tracker's) or `Config.Features` add to the score of a detection. Feature states then live in every leaf and must implement `Clone` (`mht.Branching`), as every branch needs its own. `-features state` asks for them, but the fusion's track states cannot be copied yet, so it is refused. |

### Guesses in the scores

The files do not say what a look covered, so the probability of detection (Pd) is a guess, measured on `base` with
its truth. Of moving vehicles within 5 km of another detection of the same look, 65 % were seen, 53 % within 10 km.
Ships: 72 and 63 %. The MHT takes Pd = 0.75 (ground), 0.8 (sea), 0.9 (air), times exp(-d / 15 km), where d is the
distance to the look's nearest detection, times the chance that the speed towards the radar is above what the mode
detects (0.8, 0.5 and 15 m/s). False alarms: 0.030, 0.006 and 0.74 per look of the ground, sea and air search on
`base`, spread over a circle of 15 km (air: also over 4 km of height) and over the speeds that the mode detects. The
size of a look is the weakest part.

### Checks

`test` (seed 7), first 12 h, 187,437 radar files, both trackers on radar alone without features, from the same
recording. `docs/tracker/checks/tracker.py` counts with the newest point that names a detection: a withdrawn detection
belongs to no track until another names it. "MHT" is the default; "misses 1" is the MHT that holds missed looks
against a track, the default until the fusion judged both (below).

| What | Better | Ground GNN | MHT | misses 1 | Sea GNN | MHT | Air GNN | MHT |
|---|---|---|---|---|---|---|---|---|
| Entities with 5 or more detections | | 1,027 | 1,027 | 1,027 | 416 | 416 | 333 | 333 |
| of these with a track | high | 90.3 % | **96.0 %** | 92.1 % | 88.7 % | 88.7 % | 82.3 % | 85.0 % |
| Time covered between first and last detection | high | 23.7 % | 27.2 % | 30.5 % | 76.6 % | 78.2 % | 23.1 % | 23.0 % |
| Tracks | | 6,103 | 7,995 | 4,340 | 541 | 641 | 1,291 | 1,372 |
| Tracks per entity (3 or more of its detections) | low | 6.70 | **7.75** | 5.45 | 1.62 | 1.75 | 4.34 | 4.56 |
| Track length, median | | 13 min | 11 min | 22 min | 257 min | 185 min | 13 min | 12 min |
| False or mixed tracks | low | 3.6 % | 5.6 % | 9.2 % | 3.5 % | 1.9 % | 0.85 % | 0.73 % |
| Track purity, mean | high | 93.6 % | 90.4 % | 84.3 % | 89.8 % | 91.9 % | 96.3 % | 96.3 % |
| Detections in a track of another entity | low | 10.8 % | 10.2 % | **18.4 %** | 7.6 % | 6.4 % | 5.7 % | 5.8 % |
| ID changes for each entity and hour | low | 1.18 | **1.54** | 1.20 | 0.12 | 0.14 | 0.69 | 0.82 |
| Position error, median | | 104 m | 102 m | 118 m | 28 m | 27 m | 152 m | 159 m |
| Position error, 95 % | | 776 m | 675 m | 12.0 km | 5.9 km | 3.3 km | 642 m | 673 m |
| Position: squared error over covariance below 5.99 | 95 % | 86 % | 87 % | 79 % | 89 % | 90 % | 85 % | 84 % |

- **The MHT mixes vehicles as little as the GNN and breaks their tracks more often**: 7.75 tracks per entity against
  6.70, 1.54 ID changes an hour against 1.18. It tracks more vehicles (96 % against 90 %) and covers more of their
  time. Sea and air are about even; the sea has fewer false or mixed tracks.
- Held in full, missed looks make a track take a vehicle that passes where it would be: nearly one ground detection in
  five then ends in a track of another entity.
- Radar detections named at all: 86.6 % (GNN 80.6 %).

**Behind the fusion** (`fusion eval -brief`, same 12 h, all feeds into the fusion, the tracker on radar):

| Tracker under the fusion | Identity F1 | Purity | Identities per entity | Mixed | Ground with reports: F1 | Silent ground: F1, purity | The tracker alone: F1 |
|---|---|---|---|---|---|---|---|
| GNN | 0.686 | 0.899 | 2.93 | 0.259 | 0.641 | 0.309, 0.805 | 0.508 |
| **MHT** | **0.692** | **0.908** | 3.27 | 0.286 | **0.686** | 0.325, 0.823 | 0.493 |
| MHT, misses 1 | 0.683 | 0.889 | 3.09 | 0.346 | 0.608 | 0.359, 0.799 | 0.546 |

On `base`, first 4 h: F1 0.854 (GNN), 0.866 (MHT), 0.867 (misses 1); purity 0.952, 0.955, 0.939; identities per
entity 1.45, 1.51, 1.44; mixed 0.168, 0.178, 0.203.

| Changes of mind, MHT, test 12 h | MHT | misses 1 |
|---|---|---|
| Detections named | 165,892 | 168,456 |
| Withdrawn | 4,231 (2.6 % of named, 353 an hour) | 3,693 (2.2 %, 308 an hour) |
| Age of a withdrawn detection | median 100 s, 95 % 780 s, at most 905 s | 105 s, 787 s, 905 s |
| Withdrawals that put a detection with its entity | 1,117 | 1,018 |
| that took it away from its entity | 746 | 629 |
| between two wrong tracks | 2,368 | 2,046 |
| Confirmed tracks dropped by a change of mind | 637 | 387 |
| IDs that are a later life of a tree (letter) | 322 of 9,919 (3.2 %) | 205 of 6,034 (3.4 %) |

Time from a detection's arrival to the first point that names it:

| | Median | 90 % | 99 % |
|---|---|---|---|
| GNN | 3.5 s | 23 s | 420 s |
| MHT | 4.2 s | **129 s** | 800 s |
| MHT, misses 1 | 4.0 s | 43 s | 1,015 s |

The MHT waits 6 s for a look to be complete, and a new track is named only when it is confirmed, in the best
hypothesis. The 90 % is long because the MHT names more detections in the end, some of them minutes late: from 5 s
on, at every delay it has named at least as many detections as the GNN (plot below). A likely cause of the late ones,
not yet checked: without the miss term a rival track loses nothing when looks miss it, so it stays in the hypotheses
longer and the best one settles later.

| Cost, one core, test 12 h, machine shared (load about 37) | GNN | MHT |
|---|---|---|
| CPU for each radar file | 122 to 124 µs | 216 µs (misses 1: 220 to 226 µs) |
| Heap of the tracker, sampled after a collection every 20,000 files | 60 MB after 1 h, 131 MB after 12 h, growing (it keeps 6 h of each track) | at most 47 MB, flat |

![GNN against MHT](plots/mht-compare.png)
The MHT tracks more vehicles, mixes them as little, and breaks their tracks more often. Sea and air are about even.

![Latency](plots/mht-latency.png)
From 5 s on, the MHT has named at least as many detections as the GNN at every delay, and more in the end.

![Withdrawals](plots/mht-withdrawn.png)
Most changes of mind come within 5 minutes. The bump at 15 minutes is the time limit of a decision (`-mht-depth-s`).

### Settings

Chosen on `base`, first 2 h (23,740 radar files). M is `-mht-hypotheses`, N `-mht-depth`, misses `-mht-misses`.

| Setting | Ground: another entity's | Ground false or mixed | Sea | Air | Ground time covered | Ground tracks per entity | Withdrawn | of which better / worse | CPU a file |
|---|---|---|---|---|---|---|---|---|---|
| GNN | 3.7 % | 0.3 % | 3.7 % | 3.3 % | 47.8 % | 2.44 | | | |
| M=1, N=3, misses 1 | 4.8 % | 0.5 % | 4.1 % | 4.1 % | 52.6 % | 2.31 | 47 | 0 / 45 | 89 µs |
| M=8, N=1, misses 1 | 7.2 % | 0.8 % | 3.9 % | 5.0 % | 57.4 % | 2.00 | 101 | 23 / 32 | 104 µs |
| M=8, N=3, misses 1 | 8.1 % | 3.9 % | 3.9 % | 4.6 % | 60.3 % | 1.74 | 261 | 113 / 50 | 131 µs |
| M=8, N=6, misses 1 | 9.2 % | 8.9 % | 3.9 % | 4.1 % | 60.8 % | 1.73 | 493 | 239 / 64 | 157 µs |
| M=16, N=3, misses 1 | 7.9 % | 3.2 % | 3.9 % | 5.0 % | 60.0 % | 1.75 | 271 | 121 / 52 | 148 µs |
| M=8, N=3, misses 0.5 | 5.6 % | 3.5 % | 3.7 % | 3.1 % | 57.9 % | 2.16 | 314 | 122 / 67 | 152 µs |
| **M=8, N=3, misses off** | 3.7 % | 3.1 % | 3.1 % | 3.2 % | 54.4 % | 2.64 | 390 | 97 / 81 | 145 µs |

"Another entity's" is the share of detections in a track of another entity. Sea and air are that share too.

![Settings](plots/mht-sweep.png)

- **Misses off is the default**, chosen by the fusion behind the tracker and by ground mixing. On `base` (4 h) the
  fusion does as well as with the misses held in full (F1 0.866 against 0.867) and is purer (0.955 against 0.939). On
  `test` it is better in both (0.692 against 0.683; 0.908 against 0.889) and beats the GNN (0.686, 0.899). The tracker
  mixes ground vehicles as little as the GNN on both. Its price: tracks break more often, and the late names of the
  90 % latency. Broken tracks are what the fusion joins again; mixed ones it cannot undo. The `test` runs were
  part of the choice, so its numbers above are no longer out of sample; `base` pointed the same way.
- Held in full, misses should be right in theory: a track that a look should have seen and did not is less likely.
  But Pd is a guess (above). The likely reason for the mixing: where a look in fact did not cover a vehicle, its
  track still loses score, and a passing vehicle that fits is the cheapest way to win it back.
- For the depth, the fusion (`base`, 4 h, misses 1) found an identity F1 of 0.867 for N=3, 0.871 for N=1 and 0.873 for
  N=6, against 0.854 behind the GNN. That is too close to choose by. N=3 is the middle: it changes its mind within
  about 3 looks, less often than N=6, and keeps tracks longer than N=1.
- A single hypothesis (M=1) mixes little but is the GNN with a wait: it never withdraws a right decision.

### Tests

| Test | What it shows |
|---|---|
| `TestChangesMind` | Two vehicles meet and part. The GNN follows the wrong one for 20 detections. The MHT names them wrongly at first, withdraws all 20, and ends with none wrong. |
| `TestApart` | Things far apart: one right track each, nothing withdrawn. |
| `TestCrossing` | 40 pairs of ships or vehicles that cross at 20° or 45°; it only checks the rules of `withdrawn` and logs the rest. Ships: the MHT puts 10 and 0 detections in the wrong track, the GNN 10 and 2. Vehicles: the MHT names nearly all detections but puts 20 and 14 in the wrong track, with 6 tracks too many; the GNN names only 64 % and puts 4 and 2 in the wrong track. |
| `TestSameFilesSamePoints` | The same files give the same points, also shuffled within a moment, with 5 % of files late (2,227 points, 111 late files, 4 withdrawals). |
| `TestRestartOnS3` | Stopped halfway and started again on S3, the points equal those of a run without a stop. Other settings start over. |
| `TestFeatureHooks` | Features and a scorer join the score. They can undo the wrong choice of the crossing. A state without `Clone` is refused. |

### Known limits

- **Broken tracks and late names.** Without the miss term, the MHT breaks ground tracks more often than the GNN and
  names some detections only after minutes. With the miss term, it mixes vehicles much more. A better Pd would let
  the miss term back in.
- The size of a look and Pd are guesses (above). The files should say what a look covered.
- The latency tail is not yet broken down by cause.
- No classes and no names: the MHT is kinematic. The fusion adds them.
- `-features state` is refused until the fusion's track states can be copied (`mht.Branching`).
- A restart reads the whole run again, as the old tracker does.

## The old tracker: global nearest neighbour

`tracker feeds -tracker gnn` (`internal/feedtracker`) watches the input prefix and writes one file per track point.
It is meant to be simple and sound, not the best tracker possible. It was the default until the MHT came. Its
checks below are of all feeds; the table above is of radar alone.

### How it works

| Step | What is done |
|---|---|
| Reading | `feed.Watcher` twice a second, 32 downloads at a time, processed in order of (available, id). A minute is used once a later one has appeared, or after 3 s of real time. Raw images are not read; their classifications are. `-feeds mti` limits it to some feeds. |
| Motion | Interacting multiple model filter with a calm and an agile model (Blom and Bar-Shalom 1988). Velocity is an Ornstein-Uhlenbeck process, so speed stays possible over long gaps. Position (3D covariance) and range rate update it. |
| Domain | Air from the search mode; land or sea from the coastline (90 m grid, public geography), as a sea dwell also sees the coast road. Things on the surface are tracked along it. |
| Extended targets | A quarter of the measured HRR extent is added to the error along the line of sight, because the echo is not at the middle of a ship. |
| Association | Global nearest neighbour per dwell on likelihood against the density of unknown objects, with a term for RCS and HRR length. Gate: chi-square 99.9 %. |
| Life | Confirmed after 3 hits with enough likelihood; continues a lost track if place and velocity fit. Dropped after 30 min (ground), 3 h (sea) or 20 min (air) without news, later if it reports itself, or when too uncertain. |
| Late files | Each track remembers up to 6 h or 128 measurements. A late one is put in at its own time and everything after it is filtered again, so the result is that of files in order (tested). Files older than the memory do not move a track. |
| Self reports | An address belongs to one track. It joins the radar track that fits at the time of the report, by a clear margin; else it has its own track (id `R...`), joined later. Two reports that do not fit free the address. What reports that it stands still takes no detections, and gives up its name if radar saw the track go on. A name silent for 30 min gives way to one whose reports fit. |
| Signals | With a position: evidence for the class only. Bearings and detections are not used. |
| Classification | Evidence for the class of a track that was there at the time, else a still object (id `S...`). |
| Class | Product over the published classes with a floor, from size, strength, top speed, emitters, reports and images. Repeated radar looks count less and less. |
| Output | At confirmation, on a change of class, domain or name, when dropped, and otherwise at most every 15 s of simulated time. Tentative tracks are not written. Projections to 30 min (air 15). `sources` lists every file used since the last point and no rejected one. |
| Restart | `out/tracker.json` says how far the output is complete. A restart tracks everything again and writes only what is newer. If that file is missing or the input is another run, `out/tracks` is removed and tracking starts over. |

### Checks

`docs/tracker/checks/tracker.py` compares track files with the truth and shares no code with the tracker. A track belongs
to the entity that gave most of its measurements.

**These figures are out of sample.** The changes below were chosen on two windows of the 72 h run (seed 1, hours 0-12
and 48-60). The table is a run made afterwards: seed 5, 12 h, all feeds, 237,238 files. Its figures were looked at
before the last fix, but every choice was made on the 72 h run. Before is the tracker as it was, on the same files.

| What | Expected | Ground before | after | Sea before | after | Air before | after |
|---|---|---|---|---|---|---|---|
| Entities with 5 or more detections | | 997 | 997 | 440 | 440 | 338 | 338 |
| of these with a confirmed track | high | 91 % | 91 % | 96 % | 97 % | 90 % | 90 % |
| Time covered between first and last detection | high | 40 % | 40 % | 87 % | 87 % | 71 % | 71 % |
| Position error, median | | 84 m | 83 m | 23 m | 23 m | 108 m | 110 m |
| Position error, 95 % | | 1,574 m | 1,251 m | 651 m | **732 m** | 580 m | 608 m |
| Velocity error, median, m/s | | 2.1 | 2.1 | 0.11 | 0.11 | 1.3 | 1.3 |
| Position: squared error over covariance below 5.99 | 95 % | 87 % | 87 % | 92 % | 92 % | 87 % | 87 % |
| Velocity: the same | 95 % | 88 % | 90 % | 93 % | 93 % | 91 % | 91 % |
| Mean of the same for position (NEES) | 2 | 1e7 | **2e7** | 1e5 | **7e6** | 4e5 | 4e5 |
| False or mixed tracks | 0 | 3.1 % | 3.2 % | 2.1 % | 1.8 % | 0.7 % | 0.5 % |
| Detections given to a track of another name | 0 | 10.2 % | 8.8 % | 10.5 % | **8.0 %** | 11.4 % | 9.1 % |
| Names at the end that are right | 100 % | 97.6 % | 98.4 % | 96.3 % | 96.9 % | 98.7 % | 99.3 % |
| ID changes for each entity and hour | 0 | 1.2 | 1.2 | 0.13 | **0.19** | 0.84 | 0.85 |
| Domain right | 100 % | 96 % | 96 % | 99.7 % | 99.7 % | 99 % | 99 % |
| Likeliest class right at the end | | 59 % | 59 % | 89 % | 87 % | 56 % | 57 % |

- Errors are judged within 2 s of a true state, of which there is one a minute. Earlier figures (ground 76 %) used a curve
  through the minutes, and a car takes corners that no such curve shows. Among ground tracks that only ever held one
  entity, 97 % are inside within 1 s of a true state and 74 % half a minute away from one.
- What is left outside is wrong association. A few tracks hundreds of kilometres from their entity rule the mean NEES, so
  it says little; it did not improve. Neither did the sea's largest errors.
- The changes trade a few more tracks at sea for fewer wrong names: a ship that sets out starts a new track, which its
  next report joins to its name.

#### Why the map's scores of the 72 h run looked bad

They were 394 m typical error, 21 % of objects untracked, 40 % of tracks without an object, and a velocity uncertainty
that held 46 % of the time instead of 95 %. Hours 0-12 and 48-60 score alike, with the old tracker and the new: **nothing
degrades with time.** Most of it was the counting (`internal/score`, `internal/store` in [in-cluster-viz](https://github.com/jmbrittain25/in-cluster-viz)):

| Cause | Effect | Now |
|---|---|---|
| A track's last point has the time of its last measurement, before that of its "coasting" point, so the newest by time still said coasting | Tracks already dropped counted, and stayed on the map, for up to an hour: 27,400 of 41,300 false tracks in 12 h | The point issued last decides |
| Points were used before they were issued | Late reports and still objects (`S...`) counted before anyone knew of them: 1,000 false tracks, and a few percent of objects tracked by hindsight | Only what was issued |
| A coasting ground track is unsure by kilometres after minutes, and says so | False if its object was over 5 km off | Not called false if its own 95 % ellipse exceeds 5 km |
| The velocity covariance is of the time of the report, and was held against the velocity up to an hour later | Looks overconfident on every turn and stop | Only reports up to 20 s old |
| Speed up or down was held to 1 mm/s for ships, which heave | Outside the ellipsoid nearly always (sea: 28 % inside) | Tracker: 0.3 m/s at sea, 0.7 m/s on roads |

The new scores of the check run, from the map's own scorer in a database of its own (tracker before its last small fix):
27 % of objects untracked, 1.7 % of tracks without an object, 301 m, velocity inside 85 %. `docs/tracker/checks/tracker_map.py`,
which shares no code with it, gives:

| Seed 5, 12 h | Counted as before, old tracker | Counted anew, old tracker | Counted anew, new tracker |
|---|---|---|---|
| Objects without a track | 24 % | 27 % | 27 % |
| of ground, sea, air | 36, 3, 36 % | 41, 3, 47 % | 41, 2, 47 % |
| Tracks without an object | 31 % | 1.6 % | 1.8 % |
| Position error, median over all | 94 m | 104 m | 98 m |
| Velocity inside 95 %, ground, sea, air | not comparable | 79, 96, 88 % | 81, 96, 88 % |

The third rule matters most for false tracks: with the first two alone, 32 % became 18 % (hours 0-12 of the 72 h run),
and the third takes that to 1.6 %. Those tracks are lost, not right: on average 75 on the ground and 74 in the air at a time.

**More objects are untracked than the old score said**, as dropped tracks no longer stand in for them. Of the 27 %, 8 are
objects measured fewer than three times in half an hour, which cannot confirm a track. The page's typical error is a
mean over the domains' medians, so ground at 500 m rules it: three quarters of the ground tracks were last seen over two
minutes ago. A match is the nearest object, not surely the right one: 66 % are on the ground, 93 % at sea.

| Other check | Expected | Got |
|---|---|---|
| NEES on synthetic straight legs with turns (sea, ground, air) | 2 | 1.9, 1.9, 1.8 |
| Crossing ships, late report, dropping, seaplane and amphibian, images and signals | one right track each | pass |
| Order of files within a moment | same points | same |
| S3 run against a replay in memory (50,668 points) | identical | identical |
| Stopped and started again on S3 (synthetic files) | identical | identical |
| `sources` of the S3 run | no id twice | 57,325 ids, all unique |
| Throughput with S3 on 2 cores, first 4 h, machine shared (load 10) | 1,500 files/s | about 1,750 files/s |
| the same over all 12 h | 1,500 files/s | **1,370 files/s**, before the changes the same; S3 is the brake |
| Throughput with S3 on 2 cores, `-feeds mti` | | 2,500 files/s |
| Throughput of the tracker alone, one core, 12 h | | 2,800 files/s (before: 2,000 to 2,600) |
| Memory of the tracker's own state, 12 h | bounded | 180 MB, the same at hour 60 |

The S3 comparison, the restart and `-feeds mti` were measured on an earlier 4 h run.

### Plots

![Map](plots/map.png)
Seed 5. Tracks lie on the roads, lanes and airways. Straight orange lines across bends are gaps; those across the sea are wrong joins or aircraft taken for vehicles.

![Errors](plots/errors.png)
The last bin, 12 and more, is wrong association. On the ground and at sea such tracks also make projections err more than stated.

![Story](plots/story.png)
One ship over 12 h: the name comes after 40 minutes and settles the class at once.

![Completeness](plots/completeness.png)
Nearly all moving ships have a track. Of the vehicles, a quarter seen three times in an hour have none at a given moment. Small ground classes are mixed up.

### Known limits

- **Ground traffic is the weak spot.** Convoys and close cars on one road swap tracks at a revisit of minutes. More process noise did not help; road maps or multiple hypotheses would.
- About one in thirty named ships carries another's name, mostly after both lay in one port. Ships that never report still swap there.
- Ten times the density of unknown vehicles, against swaps, left 56 % of ground objects untracked instead of 42 %. Shorter coasting changed next to nothing. Neither was kept.
- Car, box truck, tracked and amphibious vehicles look alike to HRR at this signal strength.
- Stops are not modelled: a halted vehicle is lost and starts a new track.
- Still objects are not linked to the track that left or arrived.
- A restart reads the whole run again: about 15 minutes for a million files at the rate above.
- A file that S3 delays by more than 3 s when simulated time is slow is used late, and a replay may then differ slightly.
- The new tracker was replayed on two windows of the 72 h run, not on all of it; the old one ran through all.
