# Features on the hot path: a trade study

*First version. Simulated data: the first 6 hours of the test run (seed 7), which nothing was
learned from, behind the MHT of this repository (best hypothesis only). The library is the
honest one (`taught`, see [LIBRARY.md](LIBRARY.md)).*

The question: the RCS and HRR library belongs to the fusion. Should features also reach
the tracker, on the path of every detection, and how?

## The answer in short

**For the fused picture, no way of putting features on the hot path is worth it here.** Behind
the MHT, the fused identity F1 is 0.809 with no features on the hot path, and 0.810 to 0.817
with them: within what one run of 6 hours can tell apart. The fusion reads the features
itself, with everything that comes later.

**For the live picture of the tracker, features help**: identity F1 of the tracker alone goes
from 0.725 to 0.751 to 0.760. The cheapest way is also the best one here: **(e), RCS and length
as two more dimensions of the track's state**, with their variances and no library. It costs
26 µs of CPU for a pair of track and detection, 21 bytes at a handoff, and cannot be misled by a
wrong library. Its weakness: it says nothing useful about the class.

My advice, in this order:

1. **Keep (a)**, features in the fusion only, as the design. It needs nothing of the tracker.
2. **If the live tracks matter, add (e)** to the tracker: two numbers and their variances in
   each track.
3. **Add (b), the state from the library, only if the live picture must show a class** before
   the fusion's next round: it gives the right class for 81 % of detections at once. It costs
   15 times the CPU of (e) in this Go code and a library that every tracker process loads in
   the same version.
4. **Not (c) or (d).** Hints cost the tracker as much CPU as (b) and bring less; a scoring
   service puts the fusion on the path of every detection.

![What each way brings](plots/trade-f1.png)

## The ways

| | Way | Where the features are | What the tracker needs | `fusion eval -hot` |
|---|---|---|---|---|
| (a) | None on the hot path | the fusion only | nothing | `none` |
| (b) | A state in each track | the tracker: two lists of 189 numbers for each track, from the library file that each process loads; handed over with the track | the library file and a small piece of code | `state` |
| (c) | Hints from the fusion | the fusion, after each round of 5 minutes: class and length for each track ID | the library file, and a message each round | `hints` |
| (d) | A scoring service | the fusion, asked for each pair of track and detection | a call over the network for each detection | `service` |
| (e) | RCS and length in the state | the tracker: a level of RCS and a length, each with its variance, learned from the track's own looks | nothing but the code | `attributes` |

(d) scores as the fusion does (`Engine.Score`), so what it brings is measured in the same
process; what the network adds is measured apart (`fusion trade`). It brings about what (c)
brings, with fresher evidence.

## What they bring

The first 6 hours of the test run, behind the MHT of this repository, with the library
`taught` (`fusion eval -i test.zst -hours 6 -brief -tracker-kind mht -library taught -hot <way>`).
Swaps and breaks are for each 1000 detections, of the tracker alone.

| Way | Identity F1, tracker | with fusion | Purity, tracker | with fusion | Class right, tracker | with fusion | Swaps | Breaks |
|---|---|---|---|---|---|---|---|---|
| (a) fusion only | 0.725 | 0.809 | 0.917 | 0.911 | none | 83.2 % | 22.1 | 21.2 |
| (b) state in each track | 0.755 | 0.811 | 0.917 | 0.908 | **81.2 %** | 84.3 % | 23.4 | 19.2 |
| (c) hints after each round | 0.751 | 0.810 | 0.916 | 0.910 | none | 83.6 % | 22.4 | 18.7 |
| (e) RCS and length in the state | **0.760** | **0.817** | 0.913 | 0.912 | 3 % | 83.8 % | 23.1 | 18.9 |

- **Each way trades breaks for a few swaps**: tracks hold together longer (19 instead of 21
  breaks for each 1000 detections) and mix up a little more often.
- **The gain of the tracker is mostly lost in the fusion**, which joins the broken tracks by
  itself. What is left (0.002 to 0.008) is too small to tell from chance in one run.
- (e) helps silent aircraft most behind the fusion (F1 0.570 against 0.530); it is the one way
  whose fused result is above the others by more than 0.005, and that may still be chance.
- (c) has no class for the tracker's points, as the tracker here does not pass the hints on. It
  could. (e) names classes by length alone, and its length from the spread of the profile is
  biased: the class it names is nearly always wrong. Leave classes to the fusion there.
- (d) was not run behind the MHT. It scores as the fusion does (`Engine.Score`). Behind the
  simple GNN tracker (first hour of the base run, the simulator's library: a smoke test only)
  it gave what (c) gave: tracker alone 0.847 and 0.846, with fusion 0.909 and 0.910. The same
  smoke test put the others in the same order as the MHT does: (a) 0.830, (b) 0.867, (e) 0.873
  for the tracker alone.

## What they cost

`fusion trade -i test.zst -hours 1 -library taught`, and the runs above. CPU is of one thread
of this program (Go), measured with the thread's own clock on 3,000 detections, on a machine
that was also busy with other work (load 22 to 29 on 4 cores): take them as rough.

| Way | CPU for a pair | Pairs for each detection, MHT | Over the network | At a handoff | Library in the tracker |
|---|---|---|---|---|---|
| (a) | 0 | 0 | 0 | 0 | no |
| (b) | 392 µs to compare, 6 µs to take in | 4.7 | 0 | **1,526 bytes** a track | yes, 3.6 MB, same version everywhere |
| (c) | 386 µs | 4.7 | **8 kB each round** (5 minutes) for 516 tracks, about 16 bytes a track | 0 | yes |
| (d) | 386 µs, in the service | 4.7 | **about 1 kB a request**, for each detection | 0 | no, the service has it |
| (e) | 15 µs to compare, 12 µs to take in | 4.6 | 0 | **21 bytes** a track | no |

- **What costs is reading a look through the library**: the strength and the profile against
  26 classes at 7 sizes, at the aspect that the track's course gives. It has to be done for each
  track that a detection may belong to, because each track has another course. The MHT asks
  for 4.7 pairs for each detection (its branches), the GNN for 1.2. So (b) costs about 1.9 ms of
  CPU for each detection behind the MHT, and 0.5 ms behind the GNN. At 5,000 detections a
  second that is 9 cores, or 2.5. A C++ version with fewer sizes and aspects would be several
  times cheaper; this one is not tuned.
- **(d), a call over HTTP on this machine**, one call for each detection with all its candidates
  (16 connections, kept open): the network alone takes 0.8 to 1.1 ms (p50) and 5 to 11 ms (p99),
  at 4 to 5,000 calls a second. With scoring it is 3 ms and 14 ms at the rate of the simulation
  (4 detections a second). With 2 cores for the service on this busy machine, it fell behind at
  500 calls a second (p50 2.5 s): scoring 500 detections with 3.7 candidates each takes 0.7 s of
  CPU a second, and it did not get that. A service has to be sized for the peak rate, and the
  tracker then waits on it for every detection.

![What each way costs](plots/trade-cost.png)

## Robust to a wrong library?

The library spoilt on purpose (`fusion library -from taught -wrong 4`: each class 4 dB too bright
or dark, on average, and 16 % too long or short), in the tracker and in the fusion alike.

| Way | Identity F1, tracker | with fusion | Purity, with fusion | Class right, tracker | with fusion |
|---|---|---|---|---|---|
| (a), taught library | 0.725 | 0.809 | 0.911 | none | 83.2 % |
| (a), spoilt library | 0.725 | 0.811 | 0.906 | none | 79.2 % |
| (b), taught library | 0.755 | 0.811 | 0.908 | 81.2 % | 84.3 % |
| (b), spoilt library | 0.760 | 0.814 | 0.900 | 76.0 % | 79.9 % |
| (e), any library | 0.760 | 0.817 | 0.912 | | 83.8 % |

**A wrong library costs classes and some purity, not identities.** The state in each track
helps the tracker as much with a spoilt library as with the right one: it gains because a
track's looks agree with each other, whatever the library says they mean. (c) with the spoilt
library was not run; it reads detections through the same library as (b).

## What Justin's tracker developers would build

For (e), which I would ask for first:

1. Two more parts of the state of each track: the level of its RCS in dBsm and the log of its
   length, each with a variance. They are filtered apart from position and velocity, so the
   kinematic filter does not change.
2. From each detection: its RCS, and its extent along the line of sight, from the spread of the
   HRR profile above four times the noise, less the resolution. The course of the track says how
   much of the length that line sees.
3. The score of a pair adds the log likelihood of both against the track, less that against
   anything the radar sees in that search mode (learned as it runs), limited to −12 and +6. A
   join of two tracks adds their information.
4. At a handoff, 21 bytes; in an MHT, a copy for each branch.

`internal/fusion/attributes.go` is all of it, in 200 lines.

For (b), if a class is wanted in the live picture: load the library file (format in
[LIBRARY.md](LIBRARY.md)), read each look through it (`Prepare` and `Library.Evidence` in
`library.go`), keep two lists of 189 numbers and the count of looks from each side for each
track (`trackstate.go`), send 1.5 kB at a handoff, and write the library's ID into the points.
Every process must load the same version, and a new version is rolled out to all of them at
once.

## How to run it

```sh
fusion eval -i test.zst -hours 6 -brief -tracker-kind mht -library taught -hot state -o state.json
fusion eval ... -library wrong.lib                  # fusion library -from taught -wrong 4 -o wrong.lib
fusion trade -i test.zst -hours 1 -o trade.json      # CPU for each pair, latency of a service
python3 docs/fusion/library_plots.py <folder of the JSON files> docs/fusion/plots
```

`eval` writes, beside the usual scores, `Hot` (calls, CPU time in them, bytes at a handoff,
hints, requests) and `Changes`: how often an entity's identity changes from one detection to
the next, as a swap (to an identity that is mainly another entity's) or a break (to one that
is mainly its own), for each 1000 detections.

## Limits

- **One run of 6 hours of one simulated day**, behind one tracker. Differences of fused identity
  F1 below about 0.01 can be chance; those of the tracker alone (0.03) are larger than the
  differences between libraries, but were not repeated on another day.
- **The MHT is this repository's**, and young. Justin's keeps more hypotheses and may gain less
  or more from features.
- **The weights of the features** (how much a comparison counts, its limits) were chosen on the
  base day for the GNN and the simulator's library, not for the MHT or the honest library.
- **CPU was measured on a busy machine**, in Go, untuned. Latency was measured on one machine,
  without a real network between tracker and service; a network adds to it.
- Handoffs were not simulated: the bytes are those of the states of all tracks at the end.
- (d) was measured for latency only behind the MHT, and for what it brings behind the GNN in a
  smoke test of one hour.
