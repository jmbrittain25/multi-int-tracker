# Fusion beside a tracker

`fusion run` works next to a low-latency tracker. It reads the measurement files of
all feeds and the track files that the tracker writes, and writes what it makes of
them to a folder of its own. The tracker does not have to change.

- [REPORT.md](REPORT.md): the design, why it is so, what it achieves, and what it does not.
- [../studies/ROBUSTNESS.md](../studies/ROBUSTNESS.md): how the feeds are checked against radar and
  trusted, and how tracking holds up under false self reports, late feeds and radar revisit times.
- [MULTILOOK-CLASSIC.md](MULTILOOK-CLASSIC.md): classic extractors that read many radar looks of one entity together, and the harness that compares extractors.
- [MULTILOOK-LEARNED.md](MULTILOOK-LEARNED.md): learned readers of many looks (a one-look net and a set net), how
  they were taught, exported to ONNX and run in pure Go.
- [LIBRARY.md](LIBRARY.md): the library of radar signatures, its file, its versions, how it learns, and how
  optimistic the results with the simulator's own library were.
- [TRADE.md](TRADE.md): the trade study of features on the hot path of the tracker.
- [MULTILOOK.md](MULTILOOK.md): readers of many radar looks at once, where they plug into the fusion, their
  weights and what they cost.
- [MULTILOOK-RCS.md](MULTILOOK-RCS.md): how much RCS, length and profile shape say about identity, by
  geometry, and when looks at one entity can be compared at all.
- [../studies/MULTILOOK.md](../studies/MULTILOOK.md): report on reading many HRR and RCS looks of one entity
  together: readers compared on the same groups, identity, noise from 0.1 to 10 false alarms per
  true detection, and the fusion end to end.
- [../studies/ENTITIES.md](../studies/ENTITIES.md): report on the MHT, stable entity IDs, settings, restarts and
  scaling, the library and trust, measured each on its own and as a whole.
- This page: how to run it and what comes out.

## Run it

```sh
(cd ../multi-int-sim && go run ./cmd/sim hifi -run runs/demo -duration 6h -speed 0)       # the simulator
go run ./cmd/tracker feeds -feeds mti -features none -in runs/demo/in -out runs/demo/kinematic        # stands in for your tracker
go run ./cmd/fusion run -in runs/demo/in -tracks runs/demo/kinematic -out runs/demo/fusion
```

With containers, `docker compose --profile fusion up -d` starts both programs beside a simulator that runs
already. In [in-cluster-viz](https://github.com/jmbrittain25/in-cluster-viz), `docker compose -f compose.hifi.yaml --profile fusion up -d` starts the
simulator and the map too, and with `TRACKS=fusion` the map shows the fused tracks.
The `S3_*` and `AWS_*` variables say where the bucket is, as for every other program here.
How entities are joined is set in a file of settings (`-settings`, `FUSION_SETTINGS`): see
[Settings](#settings). `-forget 12h` (or `FUSION_FORGET`) still sets the horizon for everything.

**With your own tracker**, leave out the second command and give its output prefix as
`-tracks`. The fusion needs one file per track point, as `feed.TrackPoint` describes, and
of that only `track`, `issued`, `status` and `sources`: the IDs of the detections behind
the point. It takes positions from the detections themselves.

After a restart the fusion goes on from its newest checkpoint (see
[Restarts and scaling](#restarts-and-scaling)), or from the first file if it has none, comes to the
same results, and does not write again what is stored. **It never removes earlier results.** If the output folder holds
those of other input, other learned numbers or another version of the program, it stops and
says so: give it another `-out`. It never waits more than 20 s of real time for the tracker.

`-library` (`FUSION_LIBRARY`) names the library of radar signatures: a file, or one that comes
with the program. Results of another library count as other learned numbers. While it runs, the
fusion gathers looks at entities that say what they are (`-teach`, `FUSION_TEACH`, on unless
`off`) for the next version of the library; [LIBRARY.md](LIBRARY.md) says how that version is made.

## What it writes

All under `runs/<name>/fusion/`, with keys like those of the feeds
(`<folder>/<day>/<minute>/<time>_<id>.json`), so that `feed.Watcher` finds new files.

| Folder | One file for | Holds |
|---|---|---|
| `tracks/` | each open entity that changed in a round (every 5 minutes) | its newest state, class and name, as a `feed.TrackPoint` with the entity's ID |
| `entities/` | each version of an entity | all that is known of it: see below |
| `memory/<entity>.json` | each entity | the newest version, found by name |
| `flags/` | each minute | for each detection: the probability that it is a false alarm, and flags |
| `library.json` | the run | what the library in use says of itself: its ID, where it comes from |
| `library-looks.gob` | the run | the looks that the library was taught, for `fusion library -teach` |
| `fusion.json` | the run | how far it is |

An entity record (`feed.EntityRecord`; `fusion.Record` is the same type) holds:

- `classes`, `length_m`, `length_sigma_m`: what it is and how long, with probabilities.
- `parts`: which stretches of which tracks belong to it, each with the probability that it
  follows the one before. A consumer that wants to be careful cuts where this is low.
- `address`, `name`: from self reports, with the probability of that match.
- `emitters`, `images`, `detections_without_track`: the other files that belong to it.
- `radar_looks`: from which sides radar saw it over all passes, and how bright it was.
- `path`: its history, smoothed with everything that is known by now.
- `entity`, `version`, `status`, `into`, `split_from`, `merged_from`, `split_off`: the entity's
  own ID and what happened to it, see [Entity IDs](#entity-ids). Nothing is overwritten in
  `entities/`.

**To see what was believed at a moment**, take for each entity the newest version in `entities/`
that was issued by then, and leave out those with status `merged`. Each version holds the whole
path as it was seen at that time, so two versions show how the estimate changed.

## Entity IDs

The tracker's track IDs are not the identity of an entity: a tracker that keeps several
hypotheses changes its mind, and one object often lies in several tracks, one after the other.
The fusion gives each entity an ID of its own, such as `E0001234`. **It is never renumbered and
never given to another entity.**

After each round the fusion's sampler has its own grouping of pieces of tracks, images and
self reports into entities. A registry (`internal/fusion/identity.go`) then names them: each
entity takes the ID whose members it holds the most of, compared with what was last published
under that ID. Pieces weigh by their detections, the self reports of an address by 1,000, an
image by 2. Each ID goes to one entity at most. What follows is written as new versions:

| What happened | Versions written |
|---|---|
| Something new | a first version, `open` |
| A part of an entity is now an entity of its own | the new ID's first version has `split_from`; the old ID's version lists it in `split_off` |
| Two entities are one | the one that held less gets a version `merged` with `into`; the other lists it in `merged_from`. A self-reporting entity keeps its ID against one with more radar |
| A merge is undone | the ID that was merged comes back with a new `open` version (`split_from` names where it was), never a new ID |
| Unseen for longer than its horizon (`Registry.Horizon` if set, for settings by entity; else `-forget`, 12 h), or nothing left of it | a version `dormant`, with the whole entity. It is no longer joined by place and motion; one that reports itself comes back by its address, as `open` with the same ID |

The members of an ID that was merged into another stay its own, so it can come back with
them. An ID that a tracker's track takes over entirely (the tracker withdrew all detections of
a piece and named them in another) is merged into the entity that has them now.

**Hold.** `-id-hold 2` (the default, `Registry.Hold`) publishes a merge, a split or an undone merge
only once it was seen in two rounds in a row; `-id-hold-new 2` (`HoldNew`, default 1) gives a new
entity an ID only then, and until then its detections are under no ID. Each costs a round (5
minutes) where it applies. On `base` (first 4 h) hold 2 halves the merges and splits undone within
the hour (83 to 34 an hour) and lowers public ID changes from 0.75 to 0.71 per entity-hour;
hold-new 2 lowers them to 0.64.

**How public IDs hold up** (`fusion eval -ids FILE`): after each round, each true entity's ID is
the one that holds most of its detections of the last 10 minutes. On `test`, first 12 h, GNN
tracker, hold 2:

| IDs | changes per entity-hour | IDs per entity | purity | identity F1 over time | as issued |
|---|---|---|---|---|---|
| public (the registry) | 1.54 | 4.54 | 0.869 | 0.691 | 0.640 |
| the sampler's own (`F…`) | 2.79 | 9.55 | 0.904 | 0.598 | 0.557 |
| the tracker's tracks | 1.54 | 5.94 | 0.898 | 0.541 | 0.508 |

Public IDs change half as often as the sampler's own and as often as the tracker's, but hold
more of each entity (F1 0.691 against 0.541). They are less pure than the tracker's tracks,
because a wrong join by the fusion names two objects alike. With the stand-in for a tracker that
changes its mind (`-mind swap=1,doubt=1,fragment=1,restart=1`, 8,800 changes in 12 h) the
tracker's IDs change 2.70 times per entity-hour and their F1 falls to 0.223; the public IDs
change 1.99 times and keep F1 0.631. Behind the MHT (`-tracker-kind mht`) public IDs change 1.54 times per
entity-hour, more than the MHT's own tracks (1.29), but hold more of each entity (F1 0.680
against 0.558): most of their changes are the fusion's own joins and splits, and `-id-hold 3
-id-hold-new 2` brings them down to 1.41 (F1 0.701), at the cost of publishing a merge or split
10 minutes after the sampler first sees it.

**A tracker that changes its mind** writes `withdrawn` in a point: detections that the track
named before and gives up. The fusion takes the newest point that names a detection as the one
it belongs to: a detection named by another track moves there, one that is withdrawn is free
again for another track or as a detection without a track. Pieces that lose detections are
smoothed again in the next round, and one that loses all of them leaves the graph. Detections
are followed like this for an hour after they were named (`Cut.Hold`); a later change of mind
is not followed.

**Restarts and shards.** The registry is a plain value: its exported fields are all of its
state, as JSON. `Load` makes one ready again beside the same graph. `Adopt` takes in a record that
another copy of the fusion published, so an entity that crosses into this copy's area keeps
its ID when this copy finds the same pieces; give each copy its own `Prefix`.

## Settings

Settings say how the fusion joins what it sees into entities. Without a file, one horizon of 12 hours
and a match threshold of 0.5 apply to everything, as before, and the fusion learns what it can.

| Setting | Says | Default |
|---|---|---|
| `horizon` | how long an entity may go unseen and still be joined by place and motion, as `30m`, `12h` or `2d` | `12h` |
| `match_threshold` | the least probability for a join, by the learned model. 0.5 joins what is likelier than not; higher joins less and mixes up less, lower joins more and breaks less | 0.5 |
| `confidence` | how sure the fusion must be that an entity is of a level to use that level's settings | 0.8 |
| `by_address` | keep a small summary of a dormant entity that reports itself, so that it comes back under its own ID when its address is heard again, however long after | true |

**Levels.** `global`, then `domains` (`ground`, `maritime`, `air`), then `types` (groups of classes),
then `classes` (the IDs of `internal/class`). The types are `cars`, `heavy_vehicles`,
`military_vehicles`, `large_ships`, `small_boats`, `warships`, `airliners`, `small_aircraft` and
`military_aircraft`; `type_classes` can group the classes otherwise. An entity takes the settings of
the most specific level that has settings of its own and that it belongs to with at least that level's
`confidence`: first its likeliest class, then the type of the classes, then the domain it was seen in,
then global. What that level leaves open comes from the level above it (class, its type, the domain of
the class, global). So a new track starts with the settings of its domain, and takes those of its type
or class once enough looks, reports or images make the class sure. The settings are given anew in every
round (`Graph.Resettle`). Why a probability and not a vote: a wrong class would bring a wrong horizon,
and 0.8 makes that rare; below it the broader level is the safer guess.

**Example**: [settings.example.json](settings.example.json). A field that is left out comes from the
level above; an unknown field is an error.

```json
{
  "global":   {"horizon": "12h", "match_threshold": 0.5},
  "domains":  {"air": {"horizon": "2h"}, "maritime": {"horizon": "2d"}},
  "types":    {"small_boats": {"match_threshold": 0.7, "confidence": 0.9}},
  "classes":  {"fast_boat": {"horizon": "6h", "match_threshold": 0.8}},
  "window":   {"late": "6h", "every": "1h"},
  "learn":    {"horizon_quantile": 0.99, "precision": 0.5, "half_life": "7d"}
}
```

**Each entity record says what applied to it**: `settings` in `feed.EntityRecord` holds the level,
horizon, threshold, and whether they were learned (`Effective.Entity()`).

### Learned over time

What a person leaves open is learned from the fusion's own evidence, without the truth. A value that is
set in the file, at a level or above it, is never changed by learning. Entities that report themselves
are the teacher: radar pieces that lie under the reports of one address are of that entity, whatever the
matching made of them.

- **Horizon**: the gaps between such pieces in a row are how long radar did not see the entity. The
  horizon of a level is the quantile `horizon_quantile` (0.99) of these gaps, between 30 minutes and
  7 days. It is learned only after 12 hours of data, and each gap weighs more the less time there was
  to see one so long.
- **Threshold**: for such a piece, the model gives each piece that it could go on from a probability,
  as it would without the reports. The one under the same address is right, those of other entities are
  wrong. The threshold is the stated probability at which joins are right `precision` (0.5) of the time,
  made to rise with the stated probability first. Raise `precision` if a mix-up costs you more than a
  break.
- Each sample counts for global, its domain, and the type and class that its entity is surely of. A
  level with few samples leans on the one above it (`prior_samples`, 30), and has settings of its own
  only from `least_samples` (20). Evidence halves in weight every `half_life` (7 days), so what is
  learned follows what the fusion sees. It is brought up to date every hour of data.
- **The bias**: things that report are not like things that don't. Ships and airliners report, most
  cars don't. Classes that never report take what their type, domain or global learned.

`fusion run` keeps what it learned at `FUSION_SETTINGS_STATE` (`-settings-state`, by default
`fusion/settings-learned.json` in the bucket; empty keeps nothing) and starts from it next time;
`FUSION_SETTINGS_FRESH=true` (`-settings-fresh`) starts without it. What applied when a run began is kept
with its results as `settings-before.json`, so that a restart comes to the same results.
`"learn": {"off": true}` uses only what is set and the defaults.

### The sliding window

An entity unseen for longer than its horizon can no longer be joined by place and motion. Once data that
comes late (`window.late`, 6 hours) can no longer reach it either, it leaves the working set with its
nodes, pieces, hits and profiles, and the ID registry writes it once more as `dormant`. Of an entity that
reports itself a summary of a few kilobytes stays (what signals said of it, its emitters), so that it
comes back under its own ID when its address is heard again. The window moves every `window.every` (an
hour of data). `"window": {"off": true}` keeps everything, as before. With a horizon of 12 hours and 6 hours for late data, it takes nothing out before the
18th hour; a shorter horizon keeps the working set small from early on.

## Trust in the feeds

The fusion holds what the other feeds claim against radar, and learns how far to trust each feed
and each source in it: an address of the self reports, or one sensor. It finds false places,
copied and changed addresses, false kinds, constant sensor offsets and classifiers that are surer
than they are right. How it judges, and what it finds in simulation:
[../studies/ROBUSTNESS.md](../studies/ROBUSTNESS.md#how-the-checks-work).

It is on by default. `FUSION_TRUST=off` (or `-trust-feeds=false`) turns it off. What was learned
is kept for the next run at the key `FUSION_TRUST_STATE` (`-trust-state`, by default
`fusion/trust-state.json` in the bucket; empty keeps nothing), and `FUSION_TRUST_FRESH=true`
(`-trust-fresh`) starts without it. It writes, beside the folders above:

| Where | Holds |
|---|---|
| `consistency/` | one file for each finding and each later version of it (`feed.Finding`): its kind, the source, how likely it is, the files that show it, and why in words |
| `trust.json` | how far each feed and source is trusted now, the estimated sensor offsets, and how trust changed (`feed.TrustFile`) |
| `trust-before.json` | what was trusted when the run began, so that a restart comes to the same results |
| `warnings` | on fused track points and entity records whose own claims are doubted, the kinds of finding |

The map of [in-cluster-viz](https://github.com/jmbrittain25/in-cluster-viz) shows all of these in
its Trust window.

## Class and size in the state of a tracker

`tracker feeds -features state` keeps an estimate of class and size for each track, uses it to
match detections, and writes `classes`, `length_m` and `length_sigma_m` into the track points.
`own` (the default) compares size and strength in a simpler way, and `none` is purely kinematic.
With containers, `TRACKER_FEATURES` sets the same for the tracker beside the fusion, where `none`
is the default. A folder of tracks belongs to one choice: with another one the tracker stops and
asks for another `-out`. [REPORT.md](REPORT.md) says what it brings.

## Scores for a tracker that can take them

`Engine.Score(track, detection, course, sigma)` gives the log likelihood ratio that a
detection is the thing behind a track, from features alone. It is limited to -5 to +3.
It contains no kinematics, so a tracker can simply add it to its own score. In this
repository `feedtracker.Tracker.Scorer` takes it. It must be called in the same process:
there is no service for it yet.

## Restarts and scaling

**Restarts.** Every `FUSION_CHECKPOINT_EVERY` rounds (12, one simulated hour;
`-checkpoint-every`, 0 for none) the fusion writes a checkpoint to
`<out>/checkpoints/`: the whole state of the engine (graph, pieces, hits,
streams, entities, cutter, checks of trust, the random source, what was told),
where it was in the inputs, and what it had not written yet. It keeps the newest
`FUSION_CHECKPOINT_KEEP` (3); older ones are scratch and are removed. On a
start it reads the newest one that belongs to these results and goes on from
there, instead of reading every file again; it lists the inputs from three
minutes before the checkpoint and passes over the files it had taken. What it
writes after a restart is what a run that never stopped writes, file for file.
A checkpoint of another program version (other fields in the state), other
input or other settings is passed over, and the run starts from the first file
as before. It also writes one when it is stopped (SIGTERM).

The checkpoint is written by `internal/fusion/snap`, which saves every field of
every object that the engine leads to, unexported ones too, so a field that is
added later is saved without a change. Functions cannot be saved: a new one in
the state makes `Snapshot` fail with its name until `snapshot.go` says how to
set it again. `go test ./internal/fusion/lab -run TestRestartGivesSameOutput`
stops a replay four times, each time into a new engine, and demands the same
files and the same final state as a replay that never stopped; when it fails it
names the first field that differs. Run it after every change to the state of
the engine (`SNAPSHOT_RUN=<recording> SNAPSHOT_HOURS=3` for a longer one).
`fusion checkpoints -i <recording> -hours 12` measures size and time.

**Replicas.** With `FUSION_CELLS=3x3` (`-cells`) the fusion is one replica among
others: the area (`FUSION_AREA`, west, south, east, north) is cut into cells;
each replica owns some through leases in S3 that are written only on a
condition (no database), and the engine of a cell reads the cell and a band of
`FUSION_BAND` degrees (0.5) around it and writes the entities whose newest node
lies in it. Cells move between replicas through their checkpoints. The state of
each cell is under `<out>/shards/<cell>/` (progress, checkpoints, trust), its
flags are `flags-<cell>`, and its entities and findings have IDs that begin
with the cell's name. [../../deploy/k8s/README.md](../../deploy/k8s/README.md)
says how replicas share the work and how they scale on Kubernetes.

Until the registry of entity IDs can take over the IDs of records that a
neighbouring cell published, an entity that crosses from one cell into another
gets a new ID there; its earlier versions stay under the old one.

**Backlog and health.** Every `fusion run` answers on `FUSION_METRICS_ADDR`
(`:9090`): `/backlog` (JSON), `/metrics` (Prometheus), `/healthz` and `/readyz`.
The backlog of a cell is how far, in simulated seconds, the newest file it took
lies behind the newest input, and how many files it found and has not taken.

## Learn, measure

```sh
fusion record -run runs/day -o day.zst                # a finished run with its truth, in one file
fusion learn -hours 12 -o internal/fusion/learned.json day.zst
fusion eval -i other.zst -hours 8 -o result.json     # tracker and fusion against the truth
fusion eval ... -uses features,reports               # with some kinds of evidence only
fusion eval ... -hook                                # the tracker asks for scores
fusion eval ... -tracker state                       # another way for the tracker to use features
fusion eval ... -tracker-oracle 2                    # the truth picks among close choices: a ceiling
fusion eval ... -tracker-tile 2                      # a tracker for each 2 by 2 degrees, no handoffs
fusion eval ... -forget 4 -brief                     # another horizon for all, in hours
fusion eval ... -threshold 0.7                       # another match threshold for all
fusion eval ... -settings my.json -trace hours.jsonl # settings from a file; working set, time and memory each hour
fusion eval ... -settings-save learned.json          # keep what was learned of the settings
fusion eval ... -settings-before learned.json        # start from it; -settings-freeze keeps it as it was
fusion eval ... -learn-settings=false -window=false  # only what is set, and keep everything
fusion eval ... -library generic                     # another library: a file, or default, taught, simulator, generic
fusion eval ... -study better.lib                    # teach the library afterwards, from all stored detections
fusion eval ... -teach better.lib                    # teach it as the service does, while it runs
fusion eval ... -hot state                           # features on the hot path, for the trade study (TRADE.md)
fusion trade -i other.zst                            # what the ways of the trade study cost
fusion gate -i other.zst                             # score the flags
fusion library -generic -o generic.lib               # the library from physics alone
fusion library -from generic.lib -teach looks.gob -o next.lib   # its next version, from what runs were taught
sim looks | fusion library -i - -o simulator.lib     # the library, from the signatures of multi-int-sim
```

A run for `record` comes from multi-int-sim: `sim hifi -run runs/day -seed 103 -duration 24h -speed 0`.
`learned.json` and the libraries in `libraries/` are built into the program. Truth is used by `learn`,
`eval` and `gate` only; `run` never reads it.

## Code

| File in `internal/fusion` | Does |
|---|---|
| `evidence.go` | the common evidence space: 27 classes by 7 sizes |
| `library.go`, `libraries.go`, `libfile.go` | what classes look like in RCS and HRR, and the library file |
| `generic.go`, `study.go`, `teach.go` | the library from physics; teaching it from labelled looks, also while running |
| `trackstate.go`, `hints.go`, `attributes.go` | features for a tracker: a state in each track, hints from the fusion, RCS and length in the state |
| `cutter.go`, `piece.go`, `mind.go` | cut tracks into pieces, smooth them, gather their evidence; follow a tracker that changes its mind |
| `identity.go` | public entity IDs that are never renumbered; merges, splits and dormancy as versions |
| `graph.go`, `sample.go` | the matches that are possible, and the search for the best |
| `feeds.go`, `signals.go`, `attach.go` | self reports, images, signals, detections without a track |
| `memory.go` | entity records |
| `identity.go` | public IDs of entities, their versions and lineage |
| `mind.go` | what is left to do in the graph when the tracker changes its mind |
| `gate.go`, `hook.go` | flags before the tracker, scores for it |
| `learn.go`, `model.go` | the learned numbers |
| `settings.go`, `tuning.go`, `window.go` | settings by level, learning them from own evidence, the sliding window |
| `engine.go`, `live/` | rounds; the service on S3 |
| `snapshot.go`, `snap/` | checkpoints of the whole engine |
| `shard/`, `region/` | replicas that share the work by cells, with leases in S3 |
| `lab/` | recordings and measurements against the truth |
