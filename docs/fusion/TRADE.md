# Features on the hot path: a trade study

*First version. Simulated data: the first 6 hours of the test run (seed 7), which nothing was
learned from, behind the MHT of this repository (best hypothesis only). The library is the
honest one (`taught`, see [LIBRARY.md](LIBRARY.md)).*

The question: the RCS and HRR library belongs to the fusion. Should features also reach
the tracker, on the path of every detection, and how?

## The answer in short

ANSWER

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

BRING

## What they cost

COST

## Robust to a wrong library?

WRONG

## What Justin's tracker developers would build

BUILD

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

LIMITS
