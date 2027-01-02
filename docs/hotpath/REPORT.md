# HRR features and noise on the hot path: report

*January 2027. Simulated data only (the eastern Mediterranean scenario of multi-int-sim). Everything was tuned or
trained on seed 3 and measured on seed 7. The tracker is this repository's MHT, which stands in for the production
C++ tracker. Detailed write-ups: [EXTRACT.md](EXTRACT.md) (single-look features), [LEARN.md](LEARN.md) (the CNN),
[NOISE.md](NOISE.md) (the gate and the noise sweep), [RCS.md](RCS.md) (RCS and the trade study).*

Justin asked three things for the hot path:

1. Fast single-look feature extractors on each detection's HRR and RCS: simple logic, classical statistics and a
   learned model.
2. Noise rejection before the tracker, tested from 10 % up to 10x false alarms (10 false detections per true one).
3. A harsher trade study of features on the hot path, because he distrusts RCS from one look.

## In short

- **Noise is the big lever, and a gate before the tracker pays off.** At 10 false alarms per true detection with no
  gate, the MHT confirms nearly 5,000 tracks of noise, its CPU rises to 5.3 ms per detection, and its identity F1 is
  0.409, against 0.710 behind a perfect gate (the first 82 minutes of the test day, as far as the run with no gate got
  in its time limit).
- **The CNN gate gets most of the way.** In hybrid mode (drop what is surely noise, weigh the rest in the MHT's
  scores) it reaches 0.648 over those 82 minutes at 10x, losing 0.1 % of true detections, at 1.8 ms per detection.
  Plain dropping reaches 0.604 at 0.9 ms. Weighing everything without dropping is no better than hybrid and costs as
  much CPU as no gate. At 1x and below, plain dropping is as good as hybrid and cheaper. The gate belongs in the
  routing pod of the C++ tracker.
- **The CNN is the best single-look noise scorer.** At 1 % loss of true detections it drops 91 % of the noise in the
  ground mode, 71 % in the maritime mode and 97 % in the air mode, against 71 %, 47 % and 94 % for a logistic
  regression on hand-made features. It costs about 50 µs per detection in ONNX Runtime (0.34 ms in pure Go).
- **What one look cannot tell is noise made to look like a target**: sea spikes, clutter discretes and wind turbines.
  Those need many looks by place, in the fusion layer or a slow service that tells the gate where to drop.
- **Justin's pushback on RCS holds.** A geometry-blind RCS comparison scores the same ship as a stranger 4 times as
  often when the geometry changed (16 % against 4 % of pairs). Under an RCS as harsh as published measurements, the
  tracker's gain from RCS falls from +0.046 to +0.015 identity F1.
- **If any feature goes into the tracker's state, make it length from the spread of the profile, with no RCS**
  (`rcs-off`: +0.02 to +0.04, robust to harsh RCS, 11 bytes at a handoff). Gating RCS by geometry does not beat it,
  and richer features (finer length, shape numbers, the CNN's embedding) do worse on the hot path. Behind the fusion,
  every way is within about 0.02 of no features.
- **Latency: the hot path keeps up on one core at every ratio.** Even at 10x a detection waits under 0.1 s for the
  core (99th percentile). Updates of shown tracks come a median of about 8 s and a 95th percentile of 23 s after the
  measurement in every run, with or without noise: that is the feed's delivery delay plus the MHT waiting for a
  look's late files, not noise. Noise delays the confirmation of new tracks (median 562 s at 10x with no gate, 167 s
  with the hybrid gate, 122 s with a perfect gate).

## 1. Justin's pushback on RCS, measured

He is right about RCS from one look, and the data shows it.

- **The same ship gives a different RCS when the geometry changes.** Two looks of one ship differ by 2.2 dB (one
  standard deviation) when the side seen changes by under 2°, and by 3.5 dB beyond 45°. Vehicles differ by 4.3 to
  5.7 dB, whatever the geometry. That is with the simulator's own RCS, which is kinder than measured targets.
- **So a comparison that ignores geometry often scores the same ship as a stranger.** It speaks against the same ship
  in 16 % of pairs when the geometry changed, and in 4 % when it stayed similar. For vehicles it is against the same
  vehicle in 27 % of pairs and barely tells near vehicles apart (AUC 0.56, where 0.5 is chance).
- **The simulator's RCS was too kind.** Published X-band measurements show a car changing by more than 10 dB within a
  fraction of a degree, and Swerling-1-like look-to-look statistics. So the study added two harsher RCS models, and both
  were run:
  - a lab perturbation, `-rcs-harsh harsh`, with 4 dB of smooth aspect lobes, 2 dB of calibration per satellite and
    Swerling 3/4 per look;
  - the simulator's own `-fluctuation harsh` (multi-int-sim 43a7b3a), with attitude, vibration, multipath, screening
    and 1.5 dB of gain per satellite.
- **Under harsh RCS the ship comparison weakens, most across geometries.** Its AUC falls from 0.82 to 0.73 for
  similar geometry, and from 0.73 to 0.63 when the geometry differs.
- **Where RCS still helps** is with looks of similar geometry: consecutive looks of one pass, or the same satellite a
  few minutes later. It also helps as a coarse size cue, since ships of different classes differ by 13 to 17 dB.
  Comparing RCS only against looks of a similar geometry (`rcs-gated`) keeps that and drops the rest.

What this means for the tracker is in section 4.

## 2. Noise at up to 10x: what it costs the MHT, and what a gate saves

The noise comes from multi-int-sim at commit 05287a0, thread "Add noise returns to simulator". It has seven kinds:

- receiver false alarms
- sea spikes
- coast clutter
- land clutter
- rain
- wind turbines
- target-like clutter discretes

Their rate is set as a ratio to true detections, per search mode. True detections are identical at every ratio of
one seed, so the ratios can be compared directly. The ratios measured in the runs are about 5 % below the set ones.

The gate sits in front of the tracker. In the distributed C++ tracker it belongs in the routing pod, so a dropped
detection never costs a tracking group anything. It judges each detection alone, with no state. It can drop
(`drop`), weigh (`soft`: the log likelihood ratio of target against noise goes into every MHT score that uses the
detection), or both (`hybrid`). Its threshold was chosen on seed 3 so that 99 % of true detections pass.

The MHT's density of false alarms was fixed, measured on clean data. It can now be learned as the tracker runs
(`-clutter learn`), which is the fair baseline at high noise.

Identity F1 of the MHT alone, first 2 hours of the test recording (seed 7), against the ratio of noise to true
detections. "Perfect" is an oracle gate that uses the truth to drop 99 % of noise and 1 % of true detections, as an
upper bound:

| Noise per true detection | No gate | CNN, drop | CNN, hybrid | Logistic, drop | Perfect gate |
|---|---|---|---|---|---|
| 0.1 | 0.676 | 0.675 | 0.675 | | |
| 1 | 0.651 | **0.672** | 0.669 | 0.670 | 0.674 |
| 3 | 0.570 | 0.653 | **0.660** | | |
| 10 | 0.409 (0.321 with the old fixed clutter density), first 83 minutes only | 0.538 | **0.604** | 0.495 | 0.669 |

![Quality against the ratio of noise](plots/noise-s7-quality.png)

At 10x, the runs with no gate (and with the hand rules or SNR) hit the 25-minute limit of wall-clock time per run and
cover only the first 74 to 87 minutes of the 2 hours, and every run scores higher over the first part of the day than
over 2 hours. So the 10x row above is not a fair comparison of no gate with a gate. This one is: every gate over the
same first 82 minutes at 10x.

| First 82 minutes at 10x noise | No gate | CNN, drop | CNN, hybrid | CNN, weigh only | Perfect gate |
|---|---|---|---|---|---|
| Identity F1 | 0.409 | 0.604 | **0.648** | 0.642 | 0.710 |
| True detections lost by the gate | 0 | 0.9 % | 0.1 % | 0 | 1 % |
| Noise that reaches the MHT | 100 % | 19 % | 44 % (weighed) | 100 % (weighed) | 1 % |
| Tracks made mostly of noise | 4,819 | 1,499 | 588 | 334 | 0 |
| Most leaves held by the MHT at once | 42,000 | 14,000 | 24,000 | 42,000 | 2,600 |
| CPU per detection, gate plus MHT, one core | 5.3 ms | 0.9 ms | 1.8 ms | 5.9 ms | 0.04 ms |
| Time to first show a new track, median | 562 s | 274 s | 166 s | 135 s | 121 s |
| Cores needed at the busiest minute | 0.53 | 0.10 | 0.19 | 0.58 | 0.01 |

![Load of the MHT](plots/noise-s7-load.png) ![Cost](plots/noise-s7-cost.png)

- **Noise hurts the MHT badly from about 3x on.** At 10x with no gate, identity F1 is 0.409 with the learned clutter
  density (0.321 with the old fixed one) against 0.710 behind a perfect gate over the same 82 minutes. Nearly 5,000
  tracks of noise are confirmed. The MHT holds 15 times as many leaves, and CPU per detection rises 8-fold to 5.3 ms.
  It still keeps up on one core here (0.5 cores at the busiest minute of this scenario), but it is 5 times over the
  1 ms guideline.
- **A perfect gate would undo nearly all of it.** Over 2 hours it gives 0.669 at 10x, against 0.676 with almost no
  noise and no gate. So noise rejection before the tracker is worth a great deal, as Justin expected.
- **The CNN gate recovers most of it.** Dropping what it judges noise at the threshold that keeps 99 % of true
  detections gives 0.604 over the 82 minutes at 10x (0.538 over 2 hours). That removes 81 % of the noise, and CPU
  falls to 0.9 to 1.1 ms per detection, so it is back near the guideline.
- **Hybrid works best at high noise.** It drops only what is surely noise (the threshold keeps 99.9 % of true
  detections) and weighs the rest inside the MHT's scores, which gives 0.648 over the 82 minutes at 10x (0.604 over 2
  hours) and 0.660 at 3x. It loses 10 times fewer true detections than dropping (0.1 %), and new tracks are shown
  sooner (166 s against 274 s median). It costs more CPU than dropping (1.8 to 2.5 ms), because the weighed noise
  still starts trees. At 1x and below, plain dropping is as good or better, and cheaper.
- **Weighing everything and dropping nothing is no better than hybrid** (0.642 against 0.648) and costs as much CPU as
  no gate (5.9 ms), because every noise detection still starts trees. Dropping the surest noise is what saves the CPU.
- **What is left is noise that looks like a target and repeats in place**: sea spikes, target-like clutter discretes
  and wind turbines. One look cannot separate them. The clutter map in the MHT (`-clutter map`, a density for each
  km² cell) did not change the result (0.672 with or without it at 1x, 0.538 at 10x). The next step is to drop
  detections at places that keep making tracks which never move like a target. That needs many looks, which makes it a job for the
  fusion layer or a slow background service that sends the gate a list of places to drop.
- **Simpler gates help less.** The logistic regression on hand-made features gives 0.495 at 10x over 2 hours (the
  CNN drops: 0.538). The hand rules (weighed, not dropped) give 0.513 and SNR alone 0.413 over their first 74 and 87
  minutes, where no gate gives 0.409.
- **Updates of tracks already shown are not delayed by noise.** Their 95th percentile stays at about 23 s in every
  run: the feed's own delivery delay plus the MHT waiting for a look's late files. What noise delays is confirming
  new tracks.

## 3. Telling noise from targets with one look

Each noise score was judged on the test recording at 1x noise: 204,000 detections, 101,000 of them noise. The table
gives the share of noise a threshold drops when 1 % of true detections may be lost, then the AUC.

| Search mode | CNN | Logistic regression on features | Hand rules | SNR alone |
|---|---|---|---|---|
| ground | **91 %** (0.994) | 71 % (0.977) | 0 % (0.910) | 8 % (0.759) |
| maritime | **71 %** (0.989) | 47 % (0.972) | 23 % (0.860) | 27 % (0.928) |
| air | **97 %** (0.998) | 94 % (0.997) | 78 % (0.993) | 27 % (0.975) |

By kind of noise, with the share dropped at 1 % loss of true detections:

| Kind | Detections | CNN | Logistic |
|---|---|---|---|
| rain clutter | 5,462 | 99.5 % | 97.0 % |
| coast clutter | 11,483 | 99.3 % | 88.9 % |
| receiver false alarm | 41,400 | 93.7 % | 75.8 % |
| land clutter | 18,565 | 92.9 % | 67.3 % |
| sea spike | 20,468 | 52.5 % | 26.5 % |
| clutter discrete (made to look like a small target) | 2,644 | 25.3 % | 2.1 % |
| wind turbine | 647 | 15.0 % | 1.1 % |

- **The CNN is clearly the best single-look noise scorer.** It has 13,565 weights and three 1D convolutions over a
  128-bin chip of dB above noise, plus SNR, grazing, RCS and mode. It was trained in PyTorch on seed 3 at 1x noise.
- **It is cheap enough to run on every detection:**
  - ONNX Runtime: 53 µs per chip on one thread.
  - The pure-Go runner (`internal/hrr/nn`): 0.34 ms per chip. It matches ONNX Runtime to 1e-5 and needs no cgo.
  - The C++ tracker would load `internal/hrr/models/cnn.onnx` (opset 17).
- **What one look cannot tell.** Sea spikes, clutter discretes and wind turbines look like small boats and vehicles on
  purpose. One chip cannot separate them, but they stay in one place. Turbines and many discretes sit at fixed spots,
  which a map of places that keep making tracks could catch over time (a density map inside the MHT alone did not, see
  section 2). Sea spikes move downwind at the crest speed. This is where the fusion layer's multi-look work comes in,
  not a better single-look model.
- **The fusion's own false-alarm gate now reads these scores too.** `fusion.GateFeatures` adds the log odds of noise
  from the logistic regression and from the CNN to its ten simple numbers, refitted with `fusion learn -gate-only` on a
  fresh 6-hour day of the current simulator (seed 3). On the simulator since its noise work, whose breaking-wave false
  alarms show real bright points, the old gate's AUC on the radar's own false alarms fell to 0.973 (seed 11, 50
  minutes). Refitting alone kept it at 0.973, and with the two scores it is 0.990 (0.999 on the old simulator).
- The hand rules and SNR are easy to build and explain, but they are poor on the new noise: they drop little at 1 %
  loss of true detections.

## 4. Features in the tracker's state: the harsher trade study

Each way is a feature state of the track (`internal/hotstate`), compared with every detection a track may take, with
`Clone` for MHT branches and a few bytes at a handoff. None needs a library. Ways:

- `rcs-on`: RCS and length as two more state values (the earlier recommendation)
- `rcs-off`: length only, from the power-weighted spread of the profile, corrected for the aspect with a simple box
- `rcs-gated`: RCS compared only with looks of a similar side and grazing angle
- `length`: the aspect-corrected length of `internal/hrr`
- `learned`: the CNN's embedding and class against the track's running mean

Identity F1 of the tracker alone, then with the fusion behind it (`fusion eval -hot <way> -tracker-kind mht -library
taught`), on clean test days (seed 7, the radar's own noise only). In brackets is the tracker's gain over no features.
"Lab" is the first 6 hours of the earlier test day, with the study's own RCS perturbation off or on. "Simulator" is the
first 4 hours of a day made by multi-int-sim 43a7b3a, with its `-fluctuation` off or `harsh`. Each column has its own
baseline, because harsh RCS also changes which targets are detected.

| Way | Lab, normal RCS, 6 h | Lab, harsh RCS, 6 h | Simulator, fluctuation off, 4 h | Simulator, harsh fluctuation, 4 h | CPU, µs per detection | Handoff, bytes |
|---|---|---|---|---|---|---|
| `none` | 0.520 / 0.660 | 0.520 / 0.639 | 0.578 / 0.705 | 0.588 / 0.717 | 0 | 0 |
| `rcs-on` | 0.567 (+0.046) / 0.682 | 0.535 (+0.015) / 0.640 | 0.632 (+0.054) / 0.727 | 0.635 (+0.047) / 0.733 | 103–152 | 21 |
| `rcs-off` | 0.556 (+0.035) / 0.673 | 0.542 (+0.021) / 0.650 | 0.622 (+0.044) / 0.715 | 0.626 (+0.038) / 0.725 | 106–185 | 11 |
| `rcs-gated` | 0.556 (+0.035) / 0.681 | 0.538 (+0.018) / 0.637 | 0.620 (+0.042) / 0.725 | 0.626 (+0.038) / 0.727 | 119–160 | 28 |
| `length` | 0.537 (+0.016) / 0.672 | 0.506 (−0.015) / 0.626 | 0.598 (+0.020) / 0.718 | 0.605 (+0.017) / 0.719 | 174–361 | 43 |
| `learned` | not run | not run | 0.595 (+0.017) / 0.718 | 0.595 (+0.007) / 0.725 | 956–1429 | 45 |

![Gain over no features, by way and RCS model](plots/trade-gain.png)

- **RCS in the state helps the tracker only while RCS is kind.** With the simulator's RCS, RCS plus length (`rcs-on`)
  gives the largest gain (+0.046 to +0.054). Under the lab's harsh RCS, which matches the published look-to-look
  fluctuation, that gain falls to +0.015. The simulator's own harsh switch is milder (a repeat look differs by about 2.5 dB rms, against 6.4 dB
  with the lab's), and there `rcs-on` keeps +0.047.
- **Length from the profile alone (`rcs-off`) is the robust choice.** It gains +0.035 to +0.044 with kind RCS and
  keeps +0.021 under the lab's harsh RCS, where it beats `rcs-on`. It needs no RCS at all, only the spread of the
  profile, and 11 bytes at a handoff.
- **Gating RCS by geometry (`rcs-gated`) does not beat length alone.** It gains what `rcs-off` gains, within chance.
  It keeps most comparisons (with perfect tracks, an earlier look of similar geometry exists for 90 % of ship looks),
  but once the length is in the state, RCS against a look of the same geometry adds little to it.
- **The finer length of `internal/hrr` (`length`) is worse here than the simple spread.** It gains less (+0.016 to
  +0.020), under harsh RCS it is worse than no features (−0.015), and it costs more. Adding shape numbers
  (`length-shape`) is worse still. The likely reason, not proven, is that they keep a sharp belief fitted to the
  simulator's normal RCS, so when the RCS or the course is off they are confidently wrong. They are better for
  measuring a ship's length (EXTRACT.md) than for telling near tracks apart.
- **The CNN's embedding and class (`learned`) gain the least** where it was run (+0.017 and +0.007 on the
  simulator's two days) and cost the most (1 to 1.4 ms per detection in Go). Most of that cost is running the
  network, which the gate runs anyway, so the two could share one run. Why it gains so little is not settled. Its
  embedding was trained to bring looks of one entity together, but one chip changes with the aspect as the RCS does,
  and the network and its ratio were both fitted on the base run, so the ratio trusts it more than the test run
  bears out. It was not run on the lab arms.
- **Behind the fusion, every way is within about 0.02 of no features.** Under the lab's harsh RCS, `rcs-off` keeps
  the most there too (+0.011, against +0.001 for `rcs-on`). Features on the hot path mainly help the tracker's own
  live picture, as the first trade study found. The fusion reads the features itself, with everything that comes later.

## 5. Doppler and heading

- **Range rate is already used.** It is a row of the kinematic filter. It gives the speed along the line of sight
  only.
- **One look's extent can give the heading when the length is known.** The extent, with a known length, gives the
  aspect up to a four-fold ambiguity. The sign of the range rate cuts that to two headings, one each side of the line
  of sight. For ships whose length is known to 15 %, the heading is within 20° for 73 % of looks (median error 9.5°),
  and the speed within 16%. For vehicles it works only near broadside, and for aircraft not at all. A C++ tracker
  could start a ship track with both headings as two hypotheses. This is not built here.
- **The profiles hold no Doppler per range bin, so no micro-Doppler.** Seeing wheels, tracks, rotors or propellers
  needs range-Doppler chips or complex samples. As far as I can read STANAG 4607, its HRR segment has room for them.
  Whether Justin's radars fill that in is the question to ask first.

## 6. What the C++ tracker would build, in order

1. **A noise gate in the routing pod, before any tracking group sees the detection.** Load
   `internal/hrr/models/cnn.onnx` (opset 17, 13,565 weights) in ONNX Runtime, single thread, about 50 µs per detection.
   Build its input as `internal/hrr` does: `Chip` (128 bins of dB above the profile's noise, centred on the energy
   centroid, long targets shrunk by 2, 4, 8 and so on) and `Side` (search mode, metres per chip bin, SNR, grazing, RCS
   with its sigma, noise level); `scripts/hrr/data.py` is the same in Python. Use the
   hybrid policy: drop above the threshold that keeps 99.9 % of true detections, and send the rest with the gate's log
   likelihood ratio, log((1 − p)/p · π/(1 − π)) limited to ±10, as one more field. The threshold is set with `fusion
   hotpath -train <recording> -keep-true 0.999`; here it is one threshold for all search modes, and one for each mode
   is an easy refinement.
2. **Add that ratio to the MHT's score** of every hypothesis that takes the detection, as a new track or as an update.
   If the production tracker cannot take a new score soon, use the drop policy alone at 99 % first: it gives most of
   the gain at 10x and is the cheapest way (1.1 ms per detection in Go here, against 5.3 ms with no gate).
3. **Learn the density of false alarms as the tracker runs** (`-clutter learn` in `internal/mht`): a running count of
   detections that no track takes, for each search mode. A fixed density measured on clean data is badly wrong at high
   noise (F1 0.321 against 0.409 at 10x with no gate).
4. **Optionally, a length in each track's state** (`rcs-off`, 11 bytes at a handoff), for a gain of 0.02 to 0.04 in
   the tracker's own identity F1. No raw RCS.
5. **Later, drop repeating noise by place.** Sea spikes, clutter discretes and turbines pass any single-look gate. A
   service off the hot path (or the fusion layer) can find places that keep making tracks which never move like a
   target and send the routing pod a list of cells to drop or weigh. Not built here.
6. **Retrain on real data** before trusting any threshold: dump labelled looks (`fusion hrr-dump` reads recordings;
   a real feed needs its own labels), train with `scripts/hrr/train.py`, export with `scripts/hrr/export.py`.

## 7. Limits, and what is optimistic

- **Simulated data only.** Every model is fitted to the simulator's noise and signatures. On real 4607 HRR they must
  be retrained from labelled looks; the scripts take any dump (`fusion hrr-dump`).
- **The noise classifiers are likely optimistic.** The simulator's noise kinds were designed to be realistic, and an
  audit in the noise thread removed the tells it found (such as where the noise sat in its profile). Real clutter
  will still have more variety.
- **One test seed, a 2-hour window for the noise sweep and 4 to 6 hours for the trade study.** Differences in F1
  below about 0.01 to 0.02 can be chance.
- **The MHT is this repository's**, not the production tracker, which may suffer more from noise or less.
- **CPU was measured in Go on a shared machine.** The production tracker is C++, so take the numbers as relative.
- **Work stopped twice overnight** when the machine restarted, so some planned runs were cut. What was not run: the
  scores of the CNN's class, length and embedding heads on the test seed (LEARN.md has only the validation numbers); hours 6 to 12 for most ways of the trade study (only `none` and `rcs-on` have them); the
  `learned` way on the lab arms; and a redesign of the gated RCS table (cells by bearing, doubt about turns) that was
  started but not finished, so `rcs-gated` is the first version.

## Where it is

| Piece | Where |
|---|---|
| Single-look features, chip, noise rules and probability | `internal/hrr`, models in `internal/hrr/models` |
| CNN runner in Go, ONNX model | `internal/hrr/nn`, `internal/hrr/models/cnn.onnx`, `cnn.hnn` |
| Training and export (Python) | `scripts/hrr` |
| Noise gate | `internal/gate`; learned clutter density and map in `internal/mht` |
| Feature states for the trade study, harsh RCS | `internal/hotstate` |
| Harness | `fusion hotpath` (gate + MHT: quality, load, CPU, latency), `fusion hrr-dump`, `fusion eval -hot <way>` |
| Plots | `docs/hotpath/plots`, made by the `*_plots.py` scripts beside this page |
| JSON of every run in this report | `docs/hotpath/results/runs.tar.gz`: `noise/r<ratio>/`, `noise82/r10-82m/`, `rcs/lab/`, `rcs/sim/`, `rcs/pairs-*.json` |

## How to run it

```sh
sim hifi -run runs/n -seed 7 -duration 6h -speed 0 -noise-ratio 10      # multi-int-sim, branch of the noise thread
fusion record -run runs/n -o s7-r10.gob.zst
fusion hrr-dump -i s7-r10.gob.zst -o dump/                               # chips, features, truth, for training
python3 scripts/hrr/train.py -data dump/ -out model/ && python3 scripts/hrr/export.py -model model/ -name cnn
fusion hotpath -i s7-r10.gob.zst -hours 2 -gate cnn -policy drop -keep-true 0.99 -clutter learn \
    -train s3-r10.gob.zst -train-from 4 -train-hours 2 -o out.json
fusion eval -i s7.gob.zst -hours 6 -brief -tracker-kind mht -library taught -hot rcs-gated -o way.json
mkdir -p data && tar xzf docs/hotpath/results/runs.tar.gz -C data/                     # the runs of this report
python3 docs/hotpath/noise_plots.py --dir data/runs/noise --tag s7 --out docs/hotpath/plots \
    --gates none-fixed,none-learn,snr-drop,prob-drop,rules-soft,cnn-drop,cnn-hybrid,oracle-99-1
python3 docs/hotpath/trade_plots.py data/runs docs/hotpath/plots
```
