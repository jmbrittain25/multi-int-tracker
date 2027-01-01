# Fusion beside a tracker

`fusion run` works next to a low-latency tracker. It reads the measurement files of
all feeds and the track files that the tracker writes, and writes what it makes of
them to a folder of its own. The tracker does not have to change.

- [REPORT.md](REPORT.md): the design, why it is so, what it achieves, and what it does not.
- [../studies/ROBUSTNESS.md](../studies/ROBUSTNESS.md): how the feeds are checked against radar and
  trusted, and how tracking holds up under false self reports, late feeds and radar revisit times.
- [LIBRARY.md](LIBRARY.md): the library of radar signatures, its file, its versions, how it learns, and how
  optimistic the results with the simulator's own library were.
- [TRADE.md](TRADE.md): the trade study of features on the hot path of the tracker.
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

`-library` (`FUSION_LIBRARY`) names the library of radar signatures: a file, or one that comes
with the program. Results of another library count as other learned numbers. While it runs, the
fusion gathers looks at entities that say what they are (`-teach`, `FUSION_TEACH`, on unless
`off`) for the next version of the library; [LIBRARY.md](LIBRARY.md) says how that version is made.

## What it writes

All under `runs/<name>/fusion/`, with keys like those of the feeds
(`<folder>/<day>/<minute>/<time>_<id>.json`), so that `feed.Watcher` finds new files.

| Folder | One file for | Holds |
|---|---|---|
| `tracks/` | each entity that changed in a round (every 5 minutes) | its newest state, class and name, as a `feed.TrackPoint` |
| `entities/` | each version of an entity | all that is known of it: see below |
| `memory/<entity>.json` | each entity | the newest version, found by name |
| `flags/` | each minute | for each detection: the probability that it is a false alarm, and flags |
| `library.json` | the run | what the library in use says of itself: its ID, where it comes from |
| `library-looks.gob` | the run | the looks that the library was taught, for `fusion library -teach` |
| `fusion.json` | the run | how far it is |

An entity record (`fusion.Record`) holds:

- `classes`, `length_m`, `length_sigma_m`: what it is and how long, with probabilities.
- `parts`: which stretches of which tracks belong to it, each with the probability that it
  follows the one before. A consumer that wants to be careful cuts where this is low.
- `address`, `name`: from self reports, with the probability of that match.
- `emitters`, `images`, `detections_without_track`: the other files that belong to it.
- `radar_looks`: from which sides radar saw it over all passes, and how bright it was.
- `path`: its history, smoothed with everything that is known by now.
- `version`, `status`, `into`: nothing is overwritten in `entities/`. If two entities turn
  out to be one, the one that ends gets a last version with status `merged`.

**To see what was believed at a moment**, take for each entity the newest version in `entities/`
that was issued by then, and leave out those with status `merged`. Each version holds the whole
path as it was seen at that time, so two versions show how the estimate changed.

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
| `cutter.go`, `piece.go` | cut tracks into pieces, smooth them, gather their evidence |
| `graph.go`, `sample.go` | the matches that are possible, and the search for the best |
| `feeds.go`, `signals.go`, `attach.go` | self reports, images, signals, detections without a track |
| `memory.go` | entity records |
| `gate.go`, `hook.go` | flags before the tracker, scores for it |
| `learn.go`, `model.go` | the learned numbers |
| `engine.go`, `live/` | rounds; the service on S3 |
| `lab/` | recordings and measurements against the truth |
