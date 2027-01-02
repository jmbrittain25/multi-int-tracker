# Entity IDs, an MHT, settings, restarts, the library: report

*January 2027. Simulated data only (the eastern Mediterranean scenario of multi-int-sim). Seven pieces of work were
built side by side, each measured on its own branch, then merged into one branch per repository, tested together and
run end to end once. Plots are in [plots/entities](plots/entities).*

## In short

- **The tracker is now a multiple hypothesis tracker (MHT)** that writes only its best hypothesis, as the production
  tracker does. It changes its mind (`withdrawn` in a track point) and breaks tracks into pieces with new IDs. The old
  tracker stays behind `-tracker gnn`. The fusion does slightly better behind the MHT than behind the old tracker.
- **The fusion owns stable public entity IDs** (`E0001234`). An ID is never renumbered or reused. Merges, splits,
  undone merges and dormancy are new versions with lineage, and old versions are kept. Public IDs change about half as
  often as the fusion's internal IDs did, and they hold an entity far better than the tracker's own track IDs
  (identity F1 over time 0.67 against 0.51 behind the MHT, 12 h, everything merged).
- **The viewer finds an entity** by ID, name, address or any tracker track ID it holds. It shows the entity as it was
  believed at any time or as known now, each tracker track that makes it up in its own colour, every file tied to it
  lit on the map, and its versions with merges and splits. It works on a real end-to-end run (pictures below).
- **Joining settings** (time horizon and match threshold) exist at global, domain, type and class levels, are learned
  from entities that report themselves, and drive a sliding window that takes dormant entities out of the working set.
- **The fusion restarts from checkpoints in S3** and writes exactly what an unstopped run writes (checked file for file,
  also after `kill -9`). Replicas split the work by grid cells with leases in S3 (no database), expose a backlog for
  KEDA, and come with Kubernetes manifests. The manifests were rendered but never applied: no cluster could run here.
- **The RCS/HRR library is a versioned part of the fusion**, and every output names the version it used. The trade
  study says features on the tracker's hot path do not improve the fused picture, but do help the tracker's own tracks;
  if they go in, the cheapest way (RCS and length as two more state values, no library) is also the best.
- **Both trust weaknesses are fixed**: a classifier is judged only against references it had no part in, and a change
  of address leaves a lasting mark.
- **Several earlier results were optimistic.** The biggest: the library was the simulator's own model. With an honest
  library the class is right for 83 % of detections, not 96 %, and identity F1 is about 0.013 lower. The full list is
  under *Optimistic baselines*.
- **Scored as a whole** (section 8), the merged build behind the MHT gives identity F1 0.676 over 12 h of `test` with
  all defaults; with the simulator's library it gives 0.689, against 0.692 on the MHT's own branch, so the merge lost
  nothing measurable.

## Where it is

| Repository | What changed |
|---|---|
| multi-int-sim | Formats: `feed.EntityRecord` (`internal/feed/entity.go`), `TrackPoint.Withdrawn`, `library` on track points and entity records. Copied into the other two with `scripts/formats.sh copy`. |
| multi-int-tracker | `internal/mht` (the MHT), `internal/fusion/identity.go` (public IDs), `settings.go`, `tuning.go`, `window.go` (settings and window), `snapshot.go`, `internal/fusion/snap`, `internal/fusion/shard`, `live/cells.go`, `deploy/k8s` (restarts and scaling), `library*.go`, `cmd/fusion/trade.go` (library and trade study), trust fixes in the consistency checks. |
| in-cluster-viz | Entities table and fused tracks in ClickHouse, search, the entity view (`internal/server/web/entity.js`), `e2e/entities.cjs`. |

Detailed write-ups: the MHT in [../tracker/README.md](../tracker/README.md); settings, IDs, restarts in
[../fusion/README.md](../fusion/README.md); the library in [../fusion/LIBRARY.md](../fusion/LIBRARY.md) and the trade
study in [../fusion/TRADE.md](../fusion/TRADE.md); trust in [ROBUSTNESS.md](ROBUSTNESS.md); the viewer in
in-cluster-viz `docs/viewer/README.md`.

How results were measured: `fusion eval` replays a recorded simulator run in memory, tunes nothing on it, and scores
against the truth. `base` (seed 3) was used for tuning and learning, `test` (seed 7) for results. Most runs cover the
first 4 to 12 hours of a day, one window and one seed each, on a shared and heavily loaded machine. Differences in F1
below about 0.01 can be chance.

## 1. The MHT

A track-oriented MHT after Reid (1979) and Cox and Hingorani (1996): trees of track hypotheses per detection, the best
8 global hypotheses per cluster found with Murty's k-best assignment, N-scan decisions after 3 looks or 900 s, scores
as log likelihood ratios against false alarms, the old tracker's IMM filter. It uses radar (MTI) only and is purely
kinematic. Its output is the best hypothesis of each cluster. When it changes its mind it says so in `withdrawn`, and
a track that goes on after a break gets a later-life ID (`T0056273b`).

![MHT against the old tracker](plots/entities/mht-compare.png)

| `test`, first 12 h | Old tracker (GNN) | MHT |
|---|---|---|
| Fused identity F1 | 0.686 | 0.692 |
| Fused purity | 0.899 | 0.908 |
| Ground detections put in another entity's track | 10.8 % | 10.2 % |
| Vehicles tracked (radar only) | 90.3 % | 96.0 % |
| Detections later withdrawn | – | 2.6 %, median 100 s later, never more than 905 s |
| Time from arrival to first naming, median / 90 % | 3.5 s / 23 s | 4.2 s / 129 s |
| CPU per radar file, one core | about 120 µs | 216 µs |
| Heap over 12 h | 131 MB and growing | at most 47 MB, flat |

The MHT by default ignores looks that should have seen a track and did not (`-mht-misses -1`). Holding such misses
against tracks made the MHT steal passing vehicles (18.4 % of ground detections mixed). Without them, ground tracks
break more often (7.75 tracks per entity against 6.70), but the fusion can join broken tracks, while it cannot undo
mixed ones. The `test` runs took part in this choice, so they are not fully out of sample; `base` pointed the same way.

## 2. Stable entity IDs

After each round of the fusion, a registry compares every entity, by what it is made of, with what was last published
under each ID. Pieces of tracks weigh by their detections, the self reports of one address weigh 1000, an image 2.
An ID goes to the entity that holds most of what it held before. A merge, a split, an undone merge or a new entity is
published only when seen in 2 rounds in a row (`Hold`; `HoldNew` 1 for new entities), which stops much of the
flicker. An undone merge brings the old ID back. Each change is a new version of `feed.EntityRecord` with `split_from`,
`split_off`, `merged_from` or `into`, and no version is ever deleted. The registry takes each entity's horizon from
the settings and goes into the checkpoint with everything else, so a restart publishes the same IDs.

![ID changes per entity-hour](plots/entities/ids-changes.png)

| `test`, first 12 h: public / fusion-internal / tracker | ID changes per entity-hour | IDs per entity | Identity F1 over time |
|---|---|---|---|
| Behind the GNN | 1.54 / 2.79 / 1.54 | 4.54 / 9.55 / 5.94 | 0.691 / 0.598 / 0.541 |
| GNN with injected changes of mind | 1.99 / 3.43 / 2.70 | 5.11 / 10.59 / 9.44 | 0.631 / 0.515 / 0.223 |
| Behind the MHT, missed looks held (its ID branch) | 1.54 / 2.69 / 1.29 | 4.72 / 9.74 / 5.19 | 0.680 / 0.582 / 0.558 |
| Behind the MHT, everything merged, defaults | 1.73 / 2.99 / 1.71 | 5.03 / 10.52 / 6.74 | 0.670 / 0.566 / 0.514 |

"Identity F1 over time" scores the ID a user saw at each moment, not the final answer. Public IDs survive a tracker
that changes its mind: with injected changes the tracker's own IDs fall to 0.223 and the public IDs only to 0.631.
The last row is the merged build with the MHT's final default (missed looks left out), which breaks tracks more
often; the rows above it were measured on the ID branch.

**Public IDs change about as often as the MHT's own track IDs** (1.73 against 1.71 per entity-hour with the final
MHT; 1.54 against 1.29 with missed looks held), but each entity keeps far fewer IDs (5.0 against 6.7) and the ID a
user sees is right far more often (F1 over time 0.670 against 0.514). The extra changes come from the fusion's own
joins and splits: about 30 % of published merges are undone within the hour. A longer hold fixes most of it: on the
ID branch, hold 3 and hold-new 2 brought changes down from 1.54 to 1.41, IDs per entity to 4.30, and raised F1 over
time to 0.701, at the cost of publishing a merge or split 10 minutes after it is first seen and a new entity 5 minutes
late. It is not the default yet (see *Next steps*).

![Hold](plots/entities/ids-hold.png)

Cost: about 5 ms per round (under 0.5 % of a round) and about 200 bytes per ID kept. IDs are never dropped, so the
registry grows by roughly 3 MB per day of this traffic.

## 3. The viewer

The viewer reads `fusion/entities/` into a ClickHouse table and the fused tracks as a dataset beside the tracker's,
live and after a run. Search finds an entity by its ID, name, address, or any tracker track ID it holds. The entity
view shows, as believed at the selected time or as known now:

- its fused path, and each part of a tracker track in its own colour with the track's ID;
- every file tied to it lit, and the rest of the map dimmed: detections of its parts (following `withdrawn`), self
  reports of its address, signals of its emitters, objects in images, detections that no track took;
- a time strip of its parts and detections, its class, size, the settings that joined it, and its versions with what
  changed, linking to the entities it split from or merged with.

The pictures below are from the end-to-end run (section 8): real MHT tracks and real fusion output, no made-up data.

![An entity made of six tracker tracks, as believed at 04:00](plots/entities/viewer-desktop.jpg)

*E0000686, a tractor-trailer, as believed at 04:00 (version 25 of 43): eight parts of six MHT tracks, each in its
own colour; 60 radar detections lit; settings of class tractor_trailer, learned.*

![The same entity as known now](plots/entities/viewer-versions.jpg)

*As known now (version 43): 19 parts, including MHT later lives (`T0056273b`, `T0056273c`) and a track the MHT cut
in two (`T0069755` piece 2). The versions show a split into E0002634 at 05:25 and the merge back at 05:50.*

## 4. Joining settings, learning, and the sliding window

Settings are a JSON file with `global`, `domains`, `types` (groups of classes) and `classes`. An entity takes the most
specific level it belongs to with at least 80 % confidence, and what that level leaves open comes from the level
above. This is redone every round, so settings follow the fusion as it grows sure of what a thing is.

- **Horizon** (hours to days, `"90m"`, `"12h"`, `"2d"`): how long after its last sign an entity can still be joined.
- **Match threshold** (probability): how sure a join must be. At 0.5 the fusion behaves exactly as before.
- **Learning without truth.** Radar pieces under one address's self reports belong to one entity. The gaps between
  them give the horizon (the 99 % quantile, only after 12 h of data), and how often the model's join probabilities are
  right for them gives the threshold. Each level leans on its parent until it has enough samples. What a person set is
  never changed by learning. The learned state is kept in the bucket and carried into the next run (7 day half-life).
- **Sliding window.** Every hour, entities unseen for their horizon plus a lateness allowance leave the working set.
  A self-reporter leaves a summary, so it comes back under its ID when it reports again.

![Identity F1 against purity for threshold and horizon](plots/entities/settings-pareto.png)

| `test`, first 6 h, old tracker | Identity F1 | Purity | Mixed | IDs per entity |
|---|---|---|---|---|
| Horizon 12 h, threshold 0.3 | 0.781 | 0.908 | 0.249 | 1.76 |
| Horizon 12 h, threshold 0.5 (old behaviour) | 0.795 | 0.925 | 0.204 | 1.75 |
| Horizon 12 h, threshold 0.7 | 0.797 | 0.934 | 0.182 | 1.79 |
| Horizon 12 h, threshold 0.85 | 0.791 | 0.940 | 0.164 | 1.86 |
| Horizon 1 h / 3 h, threshold 0.5 | 0.791 / 0.792 | 0.924 / 0.925 | 0.208 / 0.200 | 1.73 / 1.74 |
| Learned on 12 h of `base`, carried over | 0.795 | 0.919 | 0.214 | 1.74 |
| Learned from nothing during the run | 0.791 | 0.915 | 0.236 | 1.75 |

The threshold is the real lever: it trades mixing (0.249 down to 0.164) against splitting (1.76 up to 1.86 IDs per
entity), with the best F1 around 0.7. By group the effect is larger: aircraft with self reports go from F1 0.73 at
0.3 to 0.88 at 0.85. **Learning did not beat the hand default on this window**: the same F1 with a little more mixing.
It learned sensible differences (ground 0.37, maritime 0.67, air 0.64; horizons of about 4 h for ground and air and
8 h for ships), but 6 hours of data cannot show the value of day-long horizons, and this is one window.

![Levels in use](plots/entities/settings-levels.png)

With settings learned on `base`, most entities use class-level settings within the first hour.

![Window](plots/entities/settings-window.png)

The window with a 1 h horizon cut the working set by a quarter after 5 hours (2,273 nodes against 2,992) at the same
F1 (0.794 against 0.791), but CPU and heap hardly changed in so short a run, because detections and pieces, which
the window does not yet drop, make up most of the memory. (The grey line is a different, heavier run that keeps a
whole day in memory; only its slope compares.)

## 5. Restarts and autoscaling

- **Checkpoints.** The whole state of the engine (graph, registry, learned settings, trust) is written to S3 every
  `FUSION_CHECKPOINT_EVERY` rounds as one zstd file, tagged with a hash of the model and settings. A restart reads the
  newest compatible one and goes on.
- **Same output after a restart**, checked file for file: 34,258 files over 3 h of `base` with four stops, and 46,462
  files on S3 after a `kill -9` in the middle of a live run. The first hard-kill test found a real nondeterminism
  (ties in a sort) that is now fixed.
- **Restart instead of replay**: reading a checkpoint takes about 1 s where replaying took 100 s after 1.5 h of data,
  and 4 s against 773 s after 7 h.

![Checkpoints](plots/entities/scale-checkpoints.png)

- **Replicas by cells.** The area is cut into grid cells with a band of overlap. Each replica takes cells through
  leases in S3 written on a condition (with a fencing token and heartbeats), chosen by rendezvous hashing. A cell moves
  between replicas through its checkpoint. One replica and two replicas with a handoff in the middle wrote the same
  2,067 files.
- **Backlog and Kubernetes.** `/backlog` (JSON), `/metrics` (Prometheus), `/healthz`, `/readyz`. `deploy/k8s` has a
  Deployment, Service, PodDisruptionBudget, ConfigMap (with settings), Secret example, a KEDA ScaledObject on the
  backlog, and a plain HPA alternative. Kubernetes could not run in this container (nested containers fail, and KEDA's
  images cannot be pulled), so the manifests are only rendered. A script applied KEDA's rule to local processes
  instead: replicas went from 1 to the maximum of 3 as the backlog grew, a `kill -9` of one replica moved its cells to
  the others, and replicas went back to 1 once the backlog was gone. At 3 replicas on this shared 4-core machine the
  backlog still grew while the simulator ran flat out, so this shows the mechanics, not capacity.

![Cells](plots/entities/scale-cells.png)

| `test`, first 6 h | 1 engine | 4 cells | 9 cells |
|---|---|---|---|
| Identity F1, IDs joined across borders | 0.795 | 0.794 | 0.773 |
| Identity F1, each cell its own IDs | 0.795 | 0.777 | 0.747 |
| CPU s, all cells in one process | 418 | 320 | 256 |

Entities that cross a border lose 0.17 of F1 unless their IDs are joined across cells. In the lab that join is a
stand-in; **in the live service it is not wired yet**: each cell writes its own IDs (`E<cell>-0001234`), and an
entity that crosses into another cell gets a new ID there. With one cell (the default) this does not arise.

## 6. The library and the hot-path trade study

The library of radar signatures (RCS and HRR by class, size and aspect) is one plain file (3.6 MB, read and checked
in 10 to 30 ms) with an ID computed from its numbers. Every output that used it names it: `library` in the fusion's
track points and entity records, `library.json` in the run. The running service gathers labelled looks, and
`fusion library -teach` makes the next version from them. The default is now an **honest** library, built from physics
and textbook values and taught by the self reports of 12 h of `base`, instead of the simulator's own model.

![Three libraries](plots/entities/library-optimism.png)

![Trade study](plots/entities/library-trade-f1.png)

| Way (`test`, first 6 h, behind the MHT) | Tracker's own F1 | Fused F1 | Class right, tracker | Cost |
|---|---|---|---|---|
| (a) Features in the fusion only | 0.725 | 0.809 | none | nothing in the tracker |
| (b) A library state in each track | 0.755 | 0.811 | 81 % | 15 times the CPU of (e), the same library in every tracker process |
| (c) Hints from the fusion after each round | 0.751 | 0.810 | none | as much CPU as (b), a message each round |
| (d) A scoring service, asked for each pair | about as (c) | about as (c) | – | 3.0 ms median, 13.8 ms at 99 %, per call over the network |
| (e) RCS and length as two more state values, no library | **0.760** | **0.817** | 3 % | 26 µs a pair, 21 bytes at a handoff |

Features on the hot path do not change the fused picture beyond what one run can tell apart; they help the tracker's
own tracks, which mostly trade breaks for a few swaps. The advice: keep (a) as the design, since it needs nothing of
the tracker. If the live tracks matter, add (e), the cheapest and best. Add (b) only if the live picture must show a
class before the fusion's next round. Not (c) or (d). (d) was only tried behind the old tracker, as a smoke test.

## 7. The two trust weaknesses

- **A classifier judged against itself.** A classifier's answer is now compared only with references it had no part
  in. Its judgments then agree with the truth in 46 of 47 cases, against 33 of 39 (clean), 23 of 32 (false types) and
  17 of 23 (offsets) before. Its trust with 20 % false types in self reports is 0.871 (was 0.774), and with sensor
  offsets 0.960 (was 0.743).
- **A change of address forgotten.** A change now leaves a lasting mark: the identity trust of self reports in the
  address-change scenario ends at 0.953 (was 0.994), and both addresses of each change found stay doubted.
- **Cost**: far fewer judgments (9 optical and 4 radar-imaging in 4 h, against 32 and 7), and of easy cases, so the
  estimate is higher than the classifier's real accuracy over all its answers (0.98 against 0.91), and in 4 hours it
  never reaches the 20 judgments after which the fusion softens an overconfident classifier.

![Classifier trust](plots/entities/trust-classifier.png)

## 8. End to end, with everything merged

One 6 h run of the simulator (seed 11, new to every piece of work) went through the merged build on local S3:
simulator → MHT → fusion → viewer, each watching the files of the one before.

- The MHT read 78,916 radar files and wrote 62,368 track points (748 confirmed tracks).
- The fusion read 161,031 files and wrote 34,818 entity versions under 3,036 public IDs: 33,854 open, 895 merged, 69
  dormant; 1,349 with `split_from`, 823 with `merged_from`. Of the 2,449 entities open at the end, 727 hold parts of two
  or more tracker tracks, at most 15. Versions per entity: median 5, at most 72.
- Every open record names its settings (mostly learned class, type and domain levels) and the library version.
- Checkpoints grew from 30 MB after 1 h to 116 MB after 5 h, each written in about 1 s.
- The viewer followed the run and showed the entities above.

This run checks that the pieces fit together. It is not a measurement: its learned settings and trust were partly
learned from an earlier pass over the same run.

**Scored as a whole.** The merged build, replayed in memory on `test` (`fusion eval`, learning settings as it goes;
outputs in [results/entities](results/entities)):

| `test`, merged build | Fused identity F1 | Purity | Public ID changes per entity-hour (tracker) | F1 over time, public / tracker |
|---|---|---|---|---|
| MHT, 12 h, all defaults (honest library) | 0.676 | 0.891 | 1.73 (1.71) | 0.670 / 0.514 |
| MHT, 12 h, the simulator's library | 0.689 | 0.897 | 1.67 (1.71) | 0.681 / 0.514 |
| MHT with missed looks held, 12 h | 0.677 | 0.873 | 1.60 (1.29) | 0.669 / 0.558 |
| MHT, 6 h, all defaults | 0.791 | 0.911 | 1.20 (1.23) | 0.789 / 0.674 |
| MHT with missed looks held, 6 h | 0.803 | 0.901 | – | – |
| Old tracker (GNN), 6 h, honest library | 0.777 | 0.910 | 1.20 (1.08) | 0.785 / 0.703 |
| Old tracker (GNN), 6 h, the simulator's library | 0.791 | 0.915 | – | – |

- **The merge lost nothing measurable.** With the simulator's library, the MHT over 12 h gives 0.689 against 0.692
  on the MHT's own branch, and the old tracker over 6 h gives exactly what the settings branch gave when learning as
  it goes (0.791).
- **The honest library costs 0.013 to 0.014 of F1** here, more than the library branch measured (0.003, behind an
  earlier MHT setting).
- **Leaving missed looks out is right over 12 h** (same F1, purity 0.891 against 0.873), though over the first 6 h
  holding them gave 0.012 more F1 at lower purity. It trades mixing for broken tracks, and the fusion can join broken
  tracks but not undo mixed ones.
- On the end-to-end run's recording, CI's check `TestFusionHelps` passes on the first 50 minutes and 2 hours (what
  CI runs); over all 6 hours the fusion raises identity F1 from 0.659 to 0.779 but lowers purity by 0.021, just past
  the check's limit of 0.02.

## Optimistic baselines

These make results look better than they would be on real data:

1. **The library.** Earlier results used the simulator's own signature model. With the honest library the class is
   right for 83 % of detections instead of 96 %, and length errors are 11 % instead of 6 %; identity F1 falls by 0.003
   on the library branch and by 0.013 to 0.014 in the merged build (section 8). The fusion's learned weights (`learned.json`) were learned with the old library and not
   relearned.
2. **The MHT's detection probability and false alarm rates were measured against the truth of `base`**, a run of the
   same simulator, because the files do not say what a look covered. Real data would need them estimated without
   truth, and the files should say what each look covered. Its default for missed looks was also chosen partly on
   `test`.
3. **The simulator's liars start after the first hour**, so most first state their true kind; a liar from its first
   report is caught only by radar or by its kind and size disagreeing.
4. **Trust judgments are few and easy** (see section 7).
5. **Changes of mind injected into the old tracker are random**, while a real MHT changes its mind where things are
   hard (crossings, convoys). The real MHT here is closer, but still a simulation with perfect sensor models and known
   noise.
6. **One window, one seed, a shared machine.** No confidence intervals; timings are noisy.
7. **Everything is simulated**: known classes, no unknown platforms, no real terrain masking errors, no sensor biases
   beyond those put in on purpose.

## Limits and next steps

- **Kubernetes and KEDA never ran.** The first step in a real cluster is to apply `deploy/k8s`, then kill pods and
  scale under load.
- **IDs across cells** are not joined in the live service (the registry has `Adopt`, not wired). Needed before running
  more than one cell.
- **The registry grows without bound** (about 200 bytes per ID). IDs dormant for several horizons should move to a cold
  store keyed by address.
- **Hold 3 / hold-new 2** measured better behind the MHT on one window; make the hold a setting of `fusion run` (and
  perhaps per level) and try it on more windows.
- **Learning** needs a multi-day check to show the value of long horizons; the window should also drop old detections
  and pieces to bound memory and checkpoints.
- **Trust** needs more judgments per hour (or longer runs) to be useful against overconfident classifiers.
- **The library's teaching** takes labels that name only a domain as teaching every class of that domain, which
  spoils some classes (seaplanes); skipping vague labels is the next library step.
- `fusion eval` still defaults to the old tracker (`-tracker-kind gnn`); `compose` and `tracker feeds` default to the
  MHT.

## How to run

```sh
# the MHT on a run in S3, as compose does (TRACKER_KIND=mht)
tracker feeds -in runs/demo/in -out runs/demo/out
# the fusion with public IDs, settings, checkpoints and the backlog
fusion run -in runs/demo/in -tracks runs/demo/out -out runs/demo/fusion -settings settings.json -metrics :9090
# measure in memory from a recording, behind the MHT, with ID scores
fusion eval -i test.zst -hours 12 -brief -tracker-kind mht -ids ids.json -o results.json
# the trade study and the library
fusion trade -i test.zst -hours 6
fusion library -teach
# Kubernetes (rendered here, not applied)
kubectl kustomize deploy/k8s
```
