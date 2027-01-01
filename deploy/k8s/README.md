# The fusion on Kubernetes

Plain Kubernetes, scaling on backlog with KEDA, all state in S3. There is no
database: the replicas meet only in S3, through leases that are written on a
condition.

| File | Holds |
|---|---|
| `namespace.yaml` | the namespace `fusion` |
| `config.yaml` | ConfigMap: prefixes, the grid of cells, checkpoints, and `settings.json` for the settings of joining |
| `secret.example.yaml` | the S3 keys, as an example; see below for pod roles |
| `deployment.yaml` | the Deployment of the replicas, its Service (port 9090), ServiceAccount and PodDisruptionBudget |
| `scaledobject.yaml` | KEDA: scale between 1 and 9 replicas on the backlog |
| `hpa.alternative.yaml` | without KEDA: a plain HorizontalPodAutoscaler |
| `kustomization.yaml` | all but the secret and the alternative |

```sh
kubectl apply --server-side -f https://github.com/kedacore/keda/releases/download/v2.18.0/keda-2.18.0.yaml
kubectl -n fusion create secret generic fusion-s3 --from-literal=AWS_ACCESS_KEY_ID=... --from-literal=AWS_SECRET_ACCESS_KEY=...
kubectl apply -k deploy/k8s
```

The image is the one of the Dockerfile at the top of the repository.

## How the replicas share the work

`FUSION_CELLS=3x3` cuts `FUSION_AREA` (west, south, east, north in degrees) into
nine cells. Each cell has an engine of its own that reads what was measured in
the cell and in a band of `FUSION_BAND` degrees around it, so that joins across
a border still work, and writes the entities whose newest node lies in the cell.

- Every 5 s each replica writes a heartbeat to `<out>/shards/replicas/<pod>.json`
  and lists the others.
- The cells go to the replicas that live by rendezvous hashing: when a replica
  comes or goes, only the cells it gains or loses move.
- A replica owns a cell through `<out>/shards/leases/<cell>.json`. It writes
  the lease only if it is missing (`If-None-Match: *`) or unchanged since it
  read it (`If-Match`), renews it every 5 s and holds it for 30 s. The token in
  the lease goes up with every new owner. An owner whose renewal finds the
  lease changed stops the cell at once, without a checkpoint.
- A cell moves through its checkpoint: the old owner stops its engine between
  two files, writes a checkpoint to `<out>/shards/<cell>/checkpoints/` and
  gives up the lease; the new owner takes it and goes on from there.
- A replica that dies loses its leases after 30 s. The others go on from the
  newest checkpoint of each of its cells and write again what came after it;
  what was stored already is not written twice (the keys are the same, and the
  progress says how far the results are stored).

More replicas than cells do nothing; `maxReplicaCount` is the number of cells.
With `FUSION_CELLS` empty, one process does all, as before, and a second one
would be refused ("another fusion writes to ... too").

## Scaling

Every replica answers on port 9090:

| Path | Gives |
|---|---|
| `/backlog` | JSON: each of its cells with `behind_s` (simulated seconds between the newest input and the newest file taken) and `waiting_files`; and for the whole, from the heartbeats of all replicas, `behind_s_sum`, `behind_s_max`, `waiting_files`, `unowned_cells`, `replicas` |
| `/metrics` | the same in the text format of Prometheus (`fusion_backlog_seconds{cell=...}`, `fusion_whole_backlog_seconds_sum`, checkpoint size and time, restore time, ...) |
| `/healthz` | 200 while the heartbeat loop runs (liveness) |
| `/readyz` | 200 once the replica has written its first heartbeat (readiness) |

KEDA's metrics-api scaler asks any pod behind the Service for `behind_s_sum`
and sets `ceil(behind_s_sum / 1800)` replicas. Scaling up is quick (30 s
window); scaling down waits 5 minutes and removes one replica every 2 minutes,
because each move costs a checkpoint and a restore.

Without KEDA, `hpa.alternative.yaml` scales on CPU, which is a poor sign of
backlog; with Prometheus and prometheus-adapter, scale on
`fusion_whole_backlog_seconds_sum` as an external metric instead.

## S3 credentials and pod roles

The program takes `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` from the
Secret. With neither set it uses the credentials of the pod's role (IRSA or EKS
Pod Identity; annotate the ServiceAccount). The role needs: read on the input
and tracker prefixes, read and write on the output prefix, and delete on
`<out>/checkpoints/`, `<out>/shards/*/checkpoints/` and `<out>/shards/replicas/`
(old checkpoints and the heartbeat of a replica that stops are removed; results
never are). The S3 service must support conditional writes
(AWS S3 does since 2024, versitygw does).

## What it costs, and what production would do instead

Every replica lists every new key and reads every file to learn where it was
measured, then drops what is not for its cells. With nine cells that is nine
times the reads of one process. The tracker of the real system already routes
measurements by region: a production layout would write the inputs under a
prefix per region (or publish them on a topic per region), so that the engine
of a cell lists and reads only its cell and its band.

## Tested

In kind, not: the nested container runtime of the test machine cannot start
pods (runc: "can't get final child's PID from pipe"), and KEDA's images could
not be pulled there. The same replicas were run as local processes, scaled by
`scripts/scale/localscale.py` with KEDA's rule; see docs/fusion/README.md.
