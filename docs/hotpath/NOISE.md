# Noise on the hot path: drop it early

*Simulated data. Tuning on seed 3, results on seed 7. See the end for what is weak.*

The question: when there is much more noise than now, up to 10 false detections for every true one, what does it
cost the low-latency tracker (the MHT that stands in for the production tracker), and how much does a gate in front
of it save that judges each detection alone and drops or weighs what looks like noise?

## Results (test recording, seed 7)

The first 2 hours of each test recording (seed 7, simulator commit 05287a0; the ratios measured are about 5 % below
the names) were run through the gate and the MHT, each setting on one core. Thresholds were chosen on hours 4 to 6 of
the base recording (seed 3) at the same ratio. The summary and its reading are in [REPORT.md](REPORT.md), section 2.
The full table, made by `docs/hotpath/noise_plots.py`:

| Setting | Ratio | F1 | Purity | Tracked | Noise tracks (h) | True lost | Noise kept | Most leaves | CPU µs/det | Latency p99 shown / new (s) | Keeps up | Cores at peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn-drop | 0.1 | 0.675 | 0.942 | 0.810 | 0 (0) | 293 | 578 | 2276 | 1099 | 57 / 1446 | yes | 0.013 |
| cnn-drop | 1 | 0.672 | 0.944 | 0.805 | 36 (14) | 293 | 6152 | 3804 | 1037 | 57 / 1843 | yes | 0.023 |
| cnn-drop | 3 | 0.653 | 0.947 | 0.799 | 391 (166) | 293 | 18769 | 6714 | 1036 | 44 / 4400 | yes | 0.049 |
| cnn-drop | 10 | 0.538 | 0.948 | 0.793 | 2346 (1391) | 293 | 62170 | 14073 | 1084 | 33 / 5354 | yes | 0.125 |
| cnn-drop-map | 1 | 0.672 | 0.944 | 0.805 | 36 (14) | 293 | 6152 | 3803 | 892 | 56 / 1843 | yes | 0.028 |
| cnn-drop-map | 10 | 0.538 | 0.948 | 0.793 | 2337 (1387) | 293 | 62170 | 14080 | 1098 | 33 / 5364 | yes | 0.142 |
| cnn-hybrid | 0.1 | 0.675 | 0.940 | 0.815 | 0 (0) | 29 | 1421 | 2385 | 870 | 72 / 1481 | yes | 0.012 |
| cnn-hybrid | 1 | 0.669 | 0.944 | 0.810 | 39 (23) | 29 | 14457 | 5382 | 1588 | 43 / 1842 | yes | 0.030 |
| cnn-hybrid | 3 | 0.660 | 0.950 | 0.803 | 163 (112) | 29 | 42849 | 10303 | 1849 | 38 / 3582 | yes | 0.076 |
| cnn-hybrid | 10 | 0.604 | 0.948 | 0.787 | 713 (624) | 29 | 143520 | 24314 | 2495 | 31 / 4685 | yes | 0.269 |
| cnn-soft (stopped at 82 min) | 10 | 0.642 | 0.951 | 0.748 | 334 (172) | 0 | 225120 | 42121 | 5936 | 28 / 3283 | yes | 0.579 |
| none-fixed (stopped at 74 min) | 10 | 0.321 | 0.952 | 0.753 | 8817 (1989) | 0 | 202557 | 42618 | 5460 | 27 / 3696 | yes | 0.508 |
| none-learn | 0.1 | 0.676 | 0.941 | 0.813 | 2 (0) | 0 | 3262 | 2715 | 687 | 61 / 1482 | yes | 0.007 |
| none-learn | 1 | 0.651 | 0.946 | 0.799 | 256 (110) | 0 | 33102 | 7895 | 2138 | 35 / 4037 | yes | 0.044 |
| none-learn | 3 | 0.570 | 0.949 | 0.787 | 1571 (868) | 0 | 98256 | 17238 | 4017 | 30 / 5086 | yes | 0.142 |
| none-learn (stopped at 83 min) | 10 | 0.409 | 0.952 | 0.750 | 4819 (1920) | 0 | 228746 | 42457 | 5338 | 27 / 4233 | yes | 0.532 |
| none-map (stopped at 86 min) | 10 | 0.399 | 0.952 | 0.754 | 5054 (2260) | 0 | 238793 | 42445 | 5565 | 27 / 4379 | yes | 0.561 |
| oracle-99-1 | 1 | 0.674 | 0.941 | 0.810 | 1 (0) | 345 | 299 | 2185 | 190 | 60 / 1512 | yes | 0.005 |
| oracle-99-1 | 10 | 0.669 | 0.943 | 0.806 | 2 (0) | 347 | 3244 | 2629 | 42 | 56 / 1459 | yes | 0.007 |
| prob-drop | 1 | 0.670 | 0.945 | 0.800 | 69 (24) | 320 | 11786 | 4743 | 992 | 55 / 2415 | yes | 0.020 |
| prob-drop | 10 | 0.495 | 0.949 | 0.782 | 3109 (1973) | 320 | 115833 | 21513 | 1511 | 29 / 5386 | yes | 0.166 |
| rules-soft | 1 | 0.656 | 0.947 | 0.801 | 139 (68) | 0 | 33102 | 7821 | 2091 | 35 / 3074 | yes | 0.047 |
| rules-soft (stopped at 74 min) | 10 | 0.513 | 0.952 | 0.746 | 2177 (729) | 0 | 201647 | 42398 | 5472 | 27 / 3666 | yes | 0.517 |
| snr-drop (stopped at 87 min) | 10 | 0.413 | 0.952 | 0.754 | 4632 (1984) | 266 | 209848 | 36689 | 5080 | 27 / 4401 | yes | 0.476 |

"True lost" and "Noise kept" are counts of detections. "Noise tracks (h)" counts confirmed tracks made mostly of noise,
with the hours from their first to their last point. Latency is at the 99th percentile, for detections first named
by a track already shown and for those named when their track was confirmed. "Cores at peak" is the CPU time that the
busiest minute of arrivals needed, over 60 s. Runs marked "stopped" hit the 25-minute wall-clock limit per run.

**At 10x, compare over the same window.** The runs marked "stopped" cover only their first 74 to 87 minutes, and every
run scores higher over the first part of the day than over 2 hours (the perfect gate: 0.710 over 82 minutes, 0.669
over 2 hours). So the main gates were run again over the first 82 minutes at 10x
(in `docs/hotpath/results/runs.tar.gz` as `noise82/r10-82m/`):

| First 82 minutes at 10x | F1 | Noise tracks | True lost | CPU µs/det | New track latency, median (s) | Cores at peak |
|---|---|---|---|---|---|---|
| none-learn | 0.409 | 4819 | 0 | 5338 | 562 | 0.53 |
| cnn-drop | 0.604 | 1499 | 0.9 % | 868 | 274 | 0.10 |
| cnn-hybrid | **0.648** | 588 | 0.1 % | 1776 | 166 | 0.19 |
| cnn-soft | 0.642 | 334 | 0 | 5936 | 135 | 0.58 |
| oracle-99-1 | 0.710 | 0 | 1 % | 44 | 121 | 0.01 |

Weighing every detection without dropping any (`soft`) makes the fewest noise tracks of the CNN's policies but is no
better than hybrid in F1 and costs as much CPU as no gate, because all the noise still starts trees. The clutter map
(`-map`) changes nothing measurable at 10x either, with or without the gate.

![Quality](plots/noise-s7-quality.png)
![Load](plots/noise-s7-load.png)
![Cost](plots/noise-s7-cost.png)
![The value of a gate, as operating points of the oracle](plots/noise-s7-oracle.png)

## Where the gate sits

```
 radar files ──► routing pod ──► gate ──► tracking groups (MHT) ──► track points ──► fusion
                                  │
                                  └─ dropped: counted, never tracked (kept for the fusion if wanted)
```

In the distributed C++ tracker the gate belongs in the pod that routes detections to the tracking groups, before any
of them. It needs one detection and no track: no state, no lock, no network. What it drops never costs a tracker a
tree, a cluster or an assignment. It is a pure function of the file, so it repeats exactly and is easy to build again:
the hand rules and the logistic regression of `internal/hrr` are a few hundred lines; the SNR gate is three numbers
for each search mode.

| Piece | Where | What |
|---|---|---|
| `internal/gate` | Go | `Scorer` (the probability that a detection is noise, from the detection alone), `Gate` (a scorer and a policy), the oracle, the SNR scorer, calibration, the soft ratio |
| `internal/gate/hrr.go` | Go | adapters for `hrr.NoiseRules` (hand rules, calibrated) and `hrr.NoiseProb` (logistic regression on the profile) of agent extract |
| `internal/mht` | Go | `Config.Noise` (the soft ratio), `Config.Clutter` and `Config.LearnClutter` (the density of false alarms), load statistics (`Stats`, `Tracker.Sample`) |
| `internal/fusion/lab/hotpath.go` | Go | the study: gate and MHT alone, quality, load, CPU time, a simulated core |
| `internal/fusion/lab/inject.go` | Go | `-inject R`: copies of real noise, for ratios the simulator did not run |
| `cmd/fusion/hotpath.go` | Go | `fusion hotpath` |
| `scripts/hotpath/noise_sweep.sh`, `noise_settings.txt` | bash | the runs of this page |
| `docs/hotpath/noise_plots.py` | Python | the plots and the tables |

With none of the new settings, the MHT writes exactly the points it wrote before (tests against hashes of the old
commit, on the test scenes of `internal/mht` and on `levant.gob.zst`).

## Policies

| Policy | What the tracker gets | Saves | Risks |
|---|---|---|---|
| `drop` | only what is less likely noise than a threshold | all the work of what is dropped | a true detection dropped is lost to the tracker |
| `soft` | everything, with the log likelihood ratio of target against noise | nothing | nothing is lost |
| `hybrid` | drops what is very surely noise (above 0.99, or a threshold chosen to keep 99.9 % of true detections), soft for the rest | most of it | little |

The threshold of a learned scorer is chosen on training hours, never on the data it is judged on: `-keep-true 0.99`
sets it so that 99 % of the true detections of the training hours pass. The same rule then holds at every ratio.

### The soft ratio

A calibrated scorer fitted where a share π of the looks was noise says p = P(noise | chip). By Bayes' rule

    p / (1 − p) = P(chip | noise) / P(chip | target) · π / (1 − π)

so the ratio of the likelihoods of the chip is

    P(chip | target) / P(chip | noise) = (1 − p) / p · π / (1 − π).

Its log (limited to ±10 nats: no single look decides) is added to the score of every use of the detection in the MHT:
the gain of a track that takes it, and the score of a new track that it starts (`gain` and `newGain` in
`internal/mht/scan.go`). The prior π of the training data comes out; the share of noise where the tracker runs is in
the tracker's own density of false alarms, below. Scorers fitted for each search mode have a π for each mode
(`hrr.NoiseProb`: ground 0.8 %, maritime 0.2 %, air 29 % on the base run).

What it can change in this MHT: a false alarm here is a tree that never confirms. The ratio is the same for every
track that could take the detection, so it cannot change which track takes it; it changes which trees confirm, and
how soon. It cannot save work: every detection still starts a tree.

## The density of false alarms

The MHT scores a detection against the density of false alarms. That density was measured on the base run (0.030,
0.006 and 0.74 false alarms for each look of the ground, sea and air search) and was fixed. At 10 times as much noise
as true detections, a tracker told the old density takes far too much noise for things: an unfair baseline. So the
study runs each setting with

- `-clutter fixed`: the old density;
- `-clutter xK`: K times the old density;
- `-clutter learn`: learned as the tracker runs, for each search mode, from what the tracker itself calls false in
  the end: a detection that the best hypothesis gives, when it becomes final, to no track or to a track that is not
  confirmed, and the detections of tentative tracks that went without news. It counts false alarms and looks, forgets
  with a time constant of 30 minutes, starts from the old density as if from 50 looks, and never goes below a hundredth
  of it (`internal/mht/clutter.go`). A new thing whose first detections become final before it is confirmed counts as
  clutter too, so the learned density is somewhat high where there is little noise.

`-clutter map` keeps the same estimate for each cell of about a kilometre (a clutter map, as real trackers keep), so
that fixed-place noise (wind turbines, land clutter spots, discretes) raises the density only where it is. On the test
recording it changed nothing measurable (identity F1 0.672 with and without it at 1x, and 0.538 with and without it at 10x, behind the CNN gate; 2,337 tracks of noise with it against 2,346 without). Noise
that repeats in place still makes tracks: a map of places where tracks form and never move like a target, learned
over hours, would be the next step, and it belongs outside the hot path.

## How it is measured

`fusion hotpath -i REC -hours H [-gate none|oracle|snr|logistic|rules|prob] [-policy drop|soft|hybrid] [-threshold p |
-keep-true q] [-clutter fixed|learn|xK] [-features none|attributes] [-inject R] -o out.json` replays the detections in
order of arrival, on one locked thread, through the gate and the MHT. No fusion.

- **Quality**, the tracker alone against the truth: identity F1 and purity as `fusion eval` computes them, the share
  of true entities seen in a 10-minute window of which a track named a detection in it, tracks made mostly of noise
  (count and hours from their first to their last point), noise detections named by a track, true detections lost by
  the gate, swaps and breaks.
- **Load**: trees made, assignment problems ranked and solved by Murty's method, clusters decided at once because
  they grew beyond 60 trees, and every simulated minute the leaves, trees, clusters and hypotheses held.
- **CPU**: thread CPU time (clock_gettime, thread clock) of the gate and of the MHT for each detection. The MHT's is
  lumpy: most detections wait for the rest of their look, and the one that completes a look pays for all of it.
- **Latency**: one core serves the detections in order of arrival, each for the CPU time it took. The latency of a
  detection runs from its measurement to the end of the service of the detection whose call gave the first point that
  named it. It includes the 6 s that the MHT waits for late files of a look, and, for the first detections of a new
  track, the time until it is confirmed. So it is split: detections first named by a track already shown (the delay
  of the pipe) and those named when their track was confirmed. A run keeps up if the core never stays busy for 10
  minutes; `Cores` is the CPU time that the busiest minute of arrivals asked for, over 60 s.

## Limits

- **Simulated noise.** The seven kinds follow published clutter numbers, and the noise thread removed the
  give-aways that its checks found. A later fix (noise placed in its chip as targets are, multi-int-sim feb1a19) came
  after these recordings. The shipped CNN, rescored on a recording made after that fix, drops the same shares of every
  kind within 2 points, so it did not use that give-away.
- **One test seed and a 2-hour window.** Differences in F1 below about 0.01 can be chance. The ratio of 10 was run for
  all settings; 3 and 0.1 for the main ones only.
- **Wall-clock limits.** At 10x the settings without a real gate hit the limit of 25 minutes per run and cover 74 to
  87 minutes.
- **CPU in Go on a shared machine**, four runs at once. The MHT's CPU is lumpy: the detection that completes a look
  pays for all of it.
- **The gate judges one look.** It cannot tell target-like clutter that repeats in place. A list of such places from
  the fusion layer or a slow background service, handed to the gate, is not built.
- **Thresholds are chosen at the ratio of the run.** A real gate needs the share of noise where it runs: from the
  learned clutter density, or a fixed guess per search mode. `hrr.NoiseModel.ProbAt` and `gate.Rebase` move a
  probability to another prior.
