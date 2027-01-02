# Many looks read together, in the fusion

The fusion can hand the radar looks of each piece of a track, and of each entity, to a
reader of many looks (`internal/hrr/multi`): an extractor that sees a set of HRR profiles
from different sides at once, rather than one at a time. It is off by default.

    fusion eval ... -multilook stub          # or FUSION_MULTILOOK=stub; off for none
    fusion run  ... -multilook stub
    fusion learn-multi -i dev3.gob.zst -hours 6 -multilook stub -o learned-stub.json
    fusion eval ... -multilook stub -learned learned-stub.json

Extractors register themselves by name (`multi.Register`, in an `init` of their package);
`cmd/fusion/multiflags.go` imports them. `stub` (`internal/hrr/multi/multitest`) reads only
the extent of the strong bins of each look: the floor that real extractors must beat.

## Where it plugs in

| | What the reader says | Where it goes | Counted once because |
|---|---|---|---|
| Class and size | `ClassLL`, `Length`, `Width` | the class and size evidence of the piece (`Piece.Looks`) | the library reads the same profiles, so the two are **mixed**: a share `class` from the set, the rest from the library |
| ... of an entity | the same, of the kept looks of all its pieces | the entity's evidence (`Graph.Evidence`), in place of its pieces' own readings | it replaces, not adds |
| Joins | `Same` of two summaries | a term of its own in `worth()` (graph.go), for each join of a chain, limited to ±12 like other features, times the weight `same` | a term of its own |
| Noise | `NoiseProb` of each look | the log odds of a false alarm, mixed with the gate's by the share `noise`; above 0.95 the look leaves the evidence of its piece; the flags are revised | mixed, not added |

- **Class and size.** `ClassLL` gives the class; `Length` and `Width` then say which size
  within the class, normalised so that the class likelihood stays what `ClassLL` says (the
  size is not counted twice if `ClassLL` holds it). Without `ClassLL` the size alone says
  what it can of the class. The mix is convex: whatever the share, each look counts once.
- **Entities.** Each piece keeps up to 6 looks, the clearest of each sixth of the folded
  aspect and none likelier noise than not, when its profiles go (about 2 kB a look). After
  each round the kept looks of all pieces of each entity that changed (at most 64) are read
  together. That reading stands in place of its pieces' own in what the fusion says of the
  entity (class, length, settings by class); the sampler still weighs pieces, because an
  entity's reading changes with every move it tries.
- **Joins.** Each piece with a set is held against the last one before it in the chain
  that has one. `Same` only compares summaries made already, and its answer is remembered
  for each pair of sets, so the sampler, which asks for it very often, costs little more.
  The weight `same` is 0 (off) unless it was fitted or given.
- **Noise.** The gate judges each look alone; the set judges it with the others of its
  piece. A revised verdict (`revised: true`, flag `looks_together`) is written with the
  flags of the minute when the probability moved by 0.05 or crossed one half.

## Weights

`Learned.Multi` holds, for each extractor, `class`, `same` and `noise`; an extractor with
none gets `class` 0.5, `same` 0 and `noise` 0.5. `fusion learn-multi` fits them on one
recording (seed 3 in the reports, never the test seed), each on its own:

- `class`: the share that gives labelled pieces the best mean log probability of their true
  class;
- `same`: the weight that best picks the true predecessor of each labelled node among those
  that the graph offers, the other weights as learned (as `fusion learn` does for them);
- `noise`: the share that gives the hits in pieces the best mean log probability of the truth.

`-multilook-class`, `-multilook-same` and `-multilook-noise` set them by hand. The name of
the extractor joins the sum of learned numbers in `fusion.json` (only when one is used, so
the sum of runs without one does not change), and its weights are part of the learned
numbers, so a restart with another extractor asks for another `-out`, as for another library.
