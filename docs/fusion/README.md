# Fusion beside a tracker

`fusion run` works next to a low-latency tracker. It reads the measurement files of
all feeds and the track files that the tracker writes, and writes what it makes of
them to a folder of its own. The tracker does not have to change.

- [REPORT.md](REPORT.md): the design, why it is so, what it achieves, and what it does not.
- [../studies/ROBUSTNESS.md](../studies/ROBUSTNESS.md): how the feeds are checked against radar and
  trusted, and how tracking holds up under false self reports, late feeds and radar revisit times.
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
`-forget 12h` (or `FUSION_FORGET`) says how long an entity without a sign is remembered; one that
reports itself is always known again by its address.

**With your own tracker**, leave out the second command and give its output prefix as
`-tracks`. The fusion needs one file per track point, as `feed.TrackPoint` describes, and
of that only `track`, `issued`, `status` and `sources`: the IDs of the detections behind
the point. It takes positions from the detections themselves.

The fusion starts from the first file after a restart, comes to the same results, and does
not write again what is stored. **It never removes earlier results.** If the output folder holds
those of other input, other learned numbers or another version of the program, it stops and
says so: give it another `-out`. It never waits more than 20 s of real time for the tracker.

## What it writes

All under `runs/<name>/fusion/`, with keys like those of the feeds
(`<folder>/<day>/<minute>/<time>_<id>.json`), so that `feed.Watcher` finds new files.

| Folder | One file for | Holds |
|---|---|---|
| `tracks/` | each open entity that changed in a round (every 5 minutes) | its newest state, class and name, as a `feed.TrackPoint` with the entity's ID |
| `entities/` | each version of an entity | all that is known of it: see below |
| `memory/<entity>.json` | each entity | the newest version, found by name |
| `flags/` | each minute | for each detection: the probability that it is a false alarm, and flags |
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
fusion eval ... -forget 4 -brief                     # another memory time, in hours
fusion eval ... -study better.zst                    # teach the RCS and HRR library
fusion gate -i other.zst                             # score the flags
sim looks | fusion library -o internal/fusion/physics.gob.zst    # the library, from the signatures of multi-int-sim
```

A run for `record` comes from multi-int-sim: `sim hifi -run runs/day -seed 103 -duration 24h -speed 0`.
`learned.json` and `physics.gob.zst` are built into the program. Truth is used by `learn`,
`eval` and `gate` only; `run` never reads it.

## Code

| File in `internal/fusion` | Does |
|---|---|
| `evidence.go` | the common evidence space: 27 classes by 7 sizes |
| `library.go`, `study.go` | what classes look like in RCS and HRR; learning that from labelled looks |
| `cutter.go`, `piece.go` | cut tracks into pieces, smooth them, gather their evidence; follow a tracker that changes its mind |
| `graph.go`, `sample.go` | the matches that are possible, and the search for the best |
| `feeds.go`, `signals.go`, `attach.go` | self reports, images, signals, detections without a track |
| `memory.go` | entity records |
| `identity.go` | public IDs of entities, their versions and lineage |
| `mind.go` | what is left to do in the graph when the tracker changes its mind |
| `gate.go`, `hook.go` | flags before the tracker, scores for it |
| `learn.go`, `model.go` | the learned numbers |
| `engine.go`, `live/` | rounds; the service on S3 |
| `lab/` | recordings and measurements against the truth |
