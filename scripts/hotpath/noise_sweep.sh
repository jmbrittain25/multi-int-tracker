#!/usr/bin/env bash
# Runs fusion hotpath over one recording in many settings, two at a time, each
# on one core (docs/hotpath/NOISE.md).
#   scripts/hotpath/noise_sweep.sh REC.gob.zst OUTDIR HOURS [TRAIN.gob.zst TRAIN_FROM] < settings
# Each line of settings is: <name> <flags of fusion hotpath>. Lines with # are skipped.
set -u
rec=$1 out=$2 hours=$3 train=${4:-} from=${5:-0}
bin=${FUSION:-fusion}
mkdir -p "$out"
grep -v '^\s*#' | grep -v '^\s*$' | while read -r name flags; do
	t=""
	[ -n "$train" ] && t="-train $train -train-from $from -train-hours 2"
	[ -s "$out/$name.json" ] && continue
	echo "GOMAXPROCS=1 nice -n 10 $bin hotpath -i $rec -hours $hours -name $name -budget ${BUDGET:-25m} $t $flags -o $out/$name.json > $out/$name.log 2>&1"
done | xargs -P 2 -I{} bash -c '{}'
