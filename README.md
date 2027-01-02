# Multi-INT tracker

Turns the measurements of many feeds into tracks: radar detections within seconds, then
signals, images and self reports as they come in, minutes to days late.

It is one of three repositories, which meet only in files on S3 and messages on Kafka:

| Repository | Does |
|---|---|
| [multi-int-sim](https://github.com/jmbrittain25/multi-int-sim) | makes the truth and the data feeds |
| **multi-int-tracker** | turns the feeds into tracks |
| [in-cluster-viz](https://github.com/jmbrittain25/in-cluster-viz) | shows feeds, tracks and truth on a map, and scores tracks |

To see all three at work, start the map: its README has one command for everything.

## What is in it

| Program | Reads | Writes | More |
|---|---|---|---|
| `tracker feeds` | the radar files of the high-fidelity simulator, in S3 (`-tracker gnn`: all files) | one file per track point, from the best hypothesis of an MHT | [how it works, how good it is](docs/tracker/README.md) |
| `fusion run` | the same files, and the tracks of a tracker beside it | fused tracks, and a versioned memory of entities | [run it](docs/fusion/README.md), [design and results](docs/fusion/REPORT.md), [bad and late data, radar revisit](docs/studies/ROBUSTNESS.md), [entity IDs, MHT, settings, restarts](docs/studies/ENTITIES.md), [many radar looks read together](docs/studies/MULTILOOK.md) |
| `tracker live` | plain measurements from Kafka | tracks to Kafka | a simple filter for 5,000 measurements a second |
| `tracker recording` | the measurements of a recording in S3 | its tracks, beside them | the same filter |

The trackers here are simple on purpose. They stand in for a real low-latency tracker; the
fusion is made to work beside one without changing it.

## Run it

With `docker compose up -d --build` running in multi-int-sim:

```sh
docker compose up -d --build                        # tracks to runs/demo/out
docker compose --profile fusion up -d --build       # and the fusion, to runs/demo/fusion
```

`RUN=night` names another run. Without containers, against any S3 server that the
environment names (see `.env.dev`):

```sh
. ./.env.dev
go run ./cmd/tracker feeds -in runs/demo/in -out runs/demo/out
go run ./cmd/tracker recording -prefix scenarios/demo
```

On Kubernetes, with replicas that share the work and scale on their backlog:
[deploy/k8s](deploy/k8s/README.md).

[FEEDS.md](https://github.com/jmbrittain25/multi-int-sim/blob/main/docs/hifi/FEEDS.md) in multi-int-sim describes the files. No program here
reads `truth/`, but for those that learn or measure: `fusion record`, `learn`, `eval` and `gate`.

## Develop

Go is the only tool needed.

```sh
go test ./...
. ./.env.dev && go test ./...   # with S3 at hand, some tests do more
```

`internal/feed`, `wire`, `class`, `geo`, `objstore` and `kafka` are copies: multi-int-sim is the
home of the formats. Change them there, then run `scripts/formats.sh copy` here. The checks on
GitHub compare them, and use the branch of multi-int-sim with the same name if there is one.

| Folder | Holds |
|---|---|
| `internal/mht` | the multiple hypothesis tracker for radar, the default of `tracker feeds` |
| `internal/feedtracker` | the old tracker for feeds (`-tracker gnn`), and the runner and filter the MHT shares |
| `internal/fusion` | the fusion; `live` is its service, `shard` shares it among replicas, `lab` measures it against the truth |
| `deploy/k8s` | the fusion on Kubernetes, scaled by KEDA |
| `internal/tracker` | the simple filter for plain measurements |
| `internal/terrain` | where there is water |
