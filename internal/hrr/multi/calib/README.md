# What the classic extractors fit on seed 3

Everything here is fit on seed 3 (dev3); seed 7 (dev7) is only for testing.

- rcs.json: RCS by geometry (scripts/multilook/fit_classic.py rcs). SameSD and
  OtherSD are the robust spreads (dB) of the difference of RCS between two looks in
  the same geometry (10 degrees of folded aspect, grazing band, bandwidth), on
  different passes: of one entity, and of two entities of one class. Classes holds
  the mean, sd and count of RCS of every class in every geometry without
  bandwidth (18 x 4, then one over all). Trust weighs each look's RCS in the class
  likelihood; it is the best of a sweep on seed 3.
- models.json: logistic models (fit_classic.py models). noise_NAME from a run of
  `fusion multilook -x NAME -features -inject 0.3 -seed 3` on dev3, where false
  alarms of the same mode are added to every group; same_NAME from a run with
  -features and nothing added, over the pairs of window groups.
- The share of the extent that shows at each SNR (prep.go) was fit on dev3 by
  comparing extents with the true box at the aspect of the track.

To fit again:

    fusion multilook -looks dev3.npz -groups dev3-groups.npz -x classic -features -inject 0.3 -seed 3 -o f-inj.npz
    fusion multilook -looks dev3.npz -groups dev3-groups.npz -x classic -features -o f.npz
    python3 scripts/multilook/fit_classic.py models f-inj.npz f.npz dev3-groups.npz classic internal/hrr/multi/calib/models.json
