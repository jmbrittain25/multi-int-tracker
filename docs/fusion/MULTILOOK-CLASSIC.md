# Many radar looks read together: classic extractors

The fusion has no limit of latency, so it can read all the HRR looks of one
candidate entity together: over a pass of a satellite or a window of half an
hour, from several sides. This page is about extractors that do so without
learning beyond a few calibrated weights (internal/hrr/multi), and the harness
that compares any extractor on the same groups of looks (`fusion multilook`,
scripts/multilook/score.py). Simulated data only.

## What there is

- prep.go: finds the target in a look (bins well above the noise around the
  strongest, across gaps of a few metres), its power above noise, its middle, and
  its extent on the line of sight with the blur of the ends taken off. Weak
  targets lose their ends under the noise: the share that shows, by mode and SNR,
  comes from seed 3, and errors are kept as shares (sigma of the logarithm).
- single.go: the baselines. `single` reads each look alone: length = extent /
  max(|cos aspect| cos grazing, 0.1), with an honest sigma (aspect doubt, width,
  broadside), then the inverse-variance mean of the logarithms. `single_shares`
  does the same but takes width and height as shares of the length typical of the
  domain. Both leave out looks that look like noise by themselves (as a gate would)
  and give width from the classes they favour.
- extent.go: fits length and width to all extents of a set, in logarithms, with
  Huber weights, each look's doubt of aspect and a prior that the width is about
  0.35, 0.15 or 0.9 of the length (ground, sea, air) within 0.3 of the length.
  L >= W on the ground and at sea; aircraft may be wider than long.
- tomo.go: range-only tomography. Each profile is aligned (from its middle, then
  by correlation with the projection of the image so far), ramp filtered and
  back-projected along its aspect into a 48 x 48 image in the frame of the body.
  It gives the length and width of what is above 45 % of the peak and the main
  scatterers. Fewer than 3 looks or lines of sight over less than 20 degrees give
  no image (Summary.Extra: tomo_narrow = 1, tomo_coverage).
- layout.go: looks within 60 degrees of the nose or tail mapped along the body
  (the course says which end is the nose), averaged on 40 cells.
- rcs.go: RCS kept by geometry (10 degrees of folded aspect, four bands of
  grazing, bandwidth). Class likelihoods use each look's RCS against the class in
  its own geometry; two sets are compared only where their geometries match.
- match.go: up to 10 profiles per set, compared only between looks of the same
  bandwidth, aspect within 5 degrees (10 for targets over 40 m) and grazing within 4.
- noise.go: the chance that each look is a false alarm, from what it shows alone
  (peak over noise, bins above noise, flatness, extent over resolution, the share
  near the peak, SNR) and from how it agrees with the looks of its set that pass a
  one-look gate (extent against the fit at its aspect, profile against those near
  its aspect, RCS against the same geometry).
- classic.go: the `classic` extractor; registry.go: Register and Lookup by name
  (`classic`, `single`, `single_shares`).
- calib/: what was fit (calib/README.md). scripts/multilook/fit_classic.py fits it.

## Run it

```sh
go build -o fusion ./cmd/fusion
./fusion multilook -looks dev7.npz -groups dev7-groups.npz -x classic -o classic7.npz
./fusion multilook -looks dev7.npz -groups dev7-groups.npz -x single -o single7.npz
python3 scripts/multilook/score.py dev7.npz dev7-groups.npz out single=single7.npz classic=classic7.npz
```

`-inject R` adds R false alarms of the same mode from the file to every group for
each of its looks (with replacement); `-kinds 0,1` reads only truth and pass
groups (and no pairs); `-features` also writes the raw numbers behind noise and
same entity; `-rows f.npz` writes what Prepare finds in every row. score.py lists
its keys at its top, so that a Python extractor can be scored the same way.
A run of classic over 50,000 groups takes about a minute on two cores.

## Fit on seed 3, tested on seed 7

Fit on dev3 (seed 3): the share of extent that shows, the RCS table and its
spreads, the trust of RCS (a sweep of four), the width prior (a sweep of four),
the same-entity models (pairs of dev3). Noise models were fit on n0.1s3 (seed 3
with the richer noise) with one false alarm of the file added per look. Nothing
was tuned on seed 7. Tested on dev7 (today's noise) and n0.1s7 (richer noise).

## Results on seed 7

dev7, no false alarms added. Class is top-1 with the same prior for every class of
the group's domain; errors are medians of |estimate - truth| / truth.

| group kind | extractor | class top-1 | ground | maritime | air | median length error | median width error |
|---|---|---|---|---|---|---|---|
| truth | single | 0.673 | 0.560 | 0.922 | 0.599 | 0.361 | 0.041 |
| truth | single_shares | 0.715 | 0.593 | 0.936 | 0.745 | 0.141 | 0.039 |
| truth | classic | 0.737 | 0.617 | 0.945 | 0.786 | 0.149 | 0.049 |
| pass | single | 0.552 | 0.449 | 0.774 | 0.442 | 0.491 | 0.061 |
| pass | single_shares | 0.583 | 0.437 | 0.829 | 0.617 | 0.178 | 0.053 |
| pass | classic | 0.588 | 0.432 | 0.841 | 0.652 | 0.191 | 0.063 |
| window | single | 0.624 | 0.515 | 0.913 | 0.551 | 0.411 | 0.044 |
| window | single_shares | 0.664 | 0.537 | 0.926 | 0.723 | 0.160 | 0.042 |
| window | classic | 0.683 | 0.552 | 0.936 | 0.773 | 0.165 | 0.053 |

Is a later window group the same entity (121,403 pairs, 15,678 the same)? Within
class: only negatives of the positives' classes, weighted to their mix.

| extractor | AUC, all negatives | TPR at 1 % FPR | AUC within class | TPR at 1 % FPR within class |
|---|---|---|---|---|
| single | 0.725 | 0.008 | 0.502 | 0.013 |
| single_shares | 0.741 | 0.007 | 0.496 | 0.010 |
| classic | 0.757 | 0.018 | 0.497 | 0.010 |

Noise: ROC AUC of the chance of a false alarm over looks in groups. "Added" rows
take false alarms of the same file (dev7: today's kinds; n0.1s7: sea, coast, land
and rain clutter, discretes, wind turbines and today's kinds); positives count
distinct rows.

| data | added | group kind | single | classic | positives / looks |
|---|---|---|---|---|---|
| dev7 | none | pass | 0.965 | 0.726 | 45 / 92573 |
| dev7 | none | window | 0.965 | 0.950 | 45 / 92573 |
| dev7 | 1 per look | truth | 0.968 | 0.986 | 5043 / 97571 |
| dev7 | 1 per look | pass | 0.969 | 0.989 | 5179 / 97707 |
| dev7 | 10 per look | truth | 0.968 | 0.984 | 5855 / 98383 |
| n0.1s7 | none | pass | 0.937 | 0.807 | 352 / 92850 |
| n0.1s7 | none | window | 0.937 | 0.925 | 352 / 92850 |
| n0.1s7 | 1 per look | truth | 0.922 | 0.955 | 10125 / 102623 |
| n0.1s7 | 1 per look | pass | 0.922 | 0.953 | 10123 / 102621 |
| n0.1s7 | 10 per look | truth | 0.922 | 0.923 | 10125 / 102623 |
| n0.1s7 | 10 per look | pass | 0.922 | 0.923 | 10125 / 102623 |
| n1s7 | none | pass | 0.878 | 0.781 | 10175 / 101769 |
| n1s7 | none | window | 0.878 | 0.817 | 10175 / 101769 |

Class right / median length error with false alarms added:

| data | added | kind | single | single_shares | classic |
|---|---|---|---|---|---|
| dev7 | none | truth | 0.673 / 0.361 | 0.715 / 0.141 | 0.737 / 0.149 |
| dev7 | 10 per look | truth | 0.656 / 0.376 | 0.687 / 0.142 | 0.710 / 0.153 |
| n0.1s7 | none | truth | 0.671 / 0.361 | 0.716 / 0.140 | 0.738 / 0.149 |
| n0.1s7 | 1 per look | truth | 0.664 / 0.349 | 0.700 / 0.150 | 0.720 / 0.161 |
| n0.1s7 | 10 per look | truth | 0.399 / 0.431 | 0.403 / 0.236 | 0.551 / 0.205 |
| n0.1s7 | 10 per look | pass | 0.348 / 0.546 | 0.347 / 0.283 | 0.414 / 0.291 |
| n1s7 | none | truth | 0.675 / 0.359 | 0.714 / 0.140 | 0.735 / 0.149 |
| n1s7 | none | pass | 0.551 / 0.487 | 0.583 / 0.177 | 0.589 / 0.190 |

What more looks bring (window groups, dev7): median length error / class right.

| looks | groups | single | single_shares | classic |
|---|---|---|---|---|
| 1 | 312 | 0.708 / 0.375 | 0.295 / 0.397 | 0.300 / 0.385 |
| 2 | 371 | 0.688 / 0.399 | 0.268 / 0.418 | 0.314 / 0.437 |
| 3-4 | 2077 | 0.588 / 0.471 | 0.263 / 0.524 | 0.304 / 0.542 |
| 5-8 | 2723 | 0.493 / 0.562 | 0.198 / 0.611 | 0.209 / 0.627 |
| 9-16 | 3743 | 0.312 / 0.733 | 0.113 / 0.770 | 0.119 / 0.794 |
| 17+ | 1084 | 0.211 / 0.846 | 0.096 / 0.860 | 0.102 / 0.876 |

Plots: plots/multilook/classic_*.png; all numbers: results/multilook/classic_*.json.
n1s7 (seed 7, newest noise at ratio 1) was scored with the same models, fit before it came.

## What it says

- More looks help a great deal: from one look to 17 or more, the length error
  falls from 0.30 to 0.10 and class right rises from 0.39 to 0.88. But most of it
  comes from having many looks, not from reading them jointly: `single_shares`,
  which reads each look alone with a typical width share, is as good on length
  (0.141 against 0.149 on truth groups) and close on class. The joint fit of
  width is poorly held by the looks (a wider width prior made length worse on
  seed 3), and the width reported is best taken from the class.
- Class: classic is right 1 to 4 points more often than the best one-look
  baseline, most for aircraft (0.786 against 0.745 on truth groups).
- RCS by geometry carries most of what tells classes apart within a domain
  (class right on seed 3 truth groups 0.57 without RCS, 0.75 with). Within one
  geometry, RCS of one entity on two passes differs by 2.7 dB (robust sd), and of
  two entities of one class by 3.1 dB: RCS tells classes, hardly members of one.
  As Justin says, RCS compared across geometries would mislead; here it never is.
- Identity: nothing here tells members of one class apart. The AUC of 0.73 to
  0.76 over all negatives comes from class and size; against negatives of the
  same class it is 0.50 for every extractor, and every feature alone (length,
  width, layout, image, RCS, matched profiles) gives 0.50 to 0.53 within class on
  seed 3. This agrees with the RCS study (MULTILOOK-RCS.md on its branch).
- Noise: judging a look against the rest of its set helps when false alarms are
  mixed with real looks (AUC 0.987 against 0.968 on dev7, 0.955 against 0.922 on
  the richer noise, one added per look). With ten per look the gain is gone on
  the richer noise (0.923 against 0.922), but classic keeps class and length far
  better (class right 0.551 against 0.403), as the fit leaves out what looks like
  noise. It does worse on the false alarms that the tracker itself put into
  groups: 0.78 (pass) and 0.82 (window) against 0.88 on n1s7 (newest noise at
  ratio 1, where 10 % of the looks in groups are noise), and 0.73 and 0.81 against
  0.97 and 0.94 on dev7 and n0.1s7 (45 and 352 of them). There whole tracks are
  clutter, and agreeing with the rest says nothing. A set that is all noise needs
  a judgement of the set, not of each look. A first try (a feature of the share of
  the set that looks like noise alone, fit on n1s3) did not help on seed 3 (0.70
  and 0.81 against 0.90) and is not in the code.
- Tomography: an image was made for 85 % of window groups (lines of sight over
  95 degrees in the median) and 37 % of pass groups (15 degrees); with 3 to 20
  profiles the images are streaky and gave nothing for identity.

## Where it is optimistic

- The class sizes (internal/class) are those the simulator draws from, with
  members within 2 %; a real class spreads more.
- The share of extent that shows and the RCS table were fit against the truth of
  the same simulator (seed 3), so they share its model of scatterers and noise.
- The aspect comes from the MHT's course; ships and aircraft have good courses
  here, ground vehicles much worse (see MULTILOOK-RCS.md).
- Added false alarms are drawn from the same file and added to groups at random;
  the noise that a tracker keeps in a track may look different. Positives of the
  rows without added noise are few (45 on dev7).

## Open

- A judgement of whole sets as noise (for tracks made of clutter).
- No comparison with the current Library on these groups yet.
- The noise models are fit with false alarms added to real groups; on tracks the
  tracker made of clutter (n1s3, n1s7) that is the wrong teacher. Fit on n1s3
  without adding, with a judgement of the whole set.
