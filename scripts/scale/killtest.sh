#!/bin/sh
# Kills the fusion hard in the middle of a run on S3 and starts it again, then
# compares what it wrote with a run that never stopped. It also says how long
# the restart took to go on from its checkpoint, against fusing from the start.
#
#   scripts/scale/killtest.sh runs/scale-sim3h 0.6
#
# The run needs in/ (the simulator's files) and kinematic/ (a tracker's). The
# results go to <run>/fusion-a (never stopped) and <run>/fusion-b (killed).
# Needs S3_* and AWS_* in the environment, fusion on the PATH, and the S3
# server's folder for the bucket in S3_DIR to compare (versitygw posix).
set -eu
run=$1
at=${2:-0.6}
dir=${S3_DIR:-/home/user/s3data/viz}
common="-in $run/in -tracks $run/kinematic -trust-fresh -metrics :9191"
progress() { cat "$dir/$1/fusion.json" 2>/dev/null | sed -n 's/.*"files": *\([0-9]*\).*/\1/p'; }
idle() { grep -q '"idle": true' "$dir/$1/fusion.json" 2>/dev/null; }

total=$(find "$dir/$run/in" "$dir/$run/kinematic" -type f | wc -l)
echo "$total files to fuse"

echo "== a: never stopped"
t0=$(date +%s.%N)
fusion run $common -out $run/fusion-a -trust-state $run/trust-a.json -checkpoint-every 0 > a.log 2>&1 &
pid=$!
until idle $run/fusion-a; do sleep 1; done
t1=$(date +%s.%N)
kill $pid; wait $pid || true
echo "a: $(echo "$t1 - $t0" | bc) s from the start to the end"

echo "== b: killed with -9 after $at of the files, then started again"
t0=$(date +%s.%N)
fusion run $common -out $run/fusion-b -trust-state $run/trust-b.json -checkpoint-every 6 > b1.log 2>&1 &
pid=$!
until [ "$(progress $run/fusion-b)" -ge "$(echo "$total * $at / 1" | bc)" ] 2>/dev/null; do sleep 0.5; done
kill -9 $pid; wait $pid || true
t1=$(date +%s.%N)
echo "b: killed after $(echo "$t1 - $t0" | bc) s at $(progress $run/fusion-b) files; checkpoints: $(ls $dir/$run/fusion-b/checkpoints | tr '\n' ' ')"
t2=$(date +%s.%N)
fusion run $common -out $run/fusion-b -trust-state $run/trust-b.json -checkpoint-every 6 > b2.log 2>&1 &
pid=$!
until grep -q "going on from a checkpoint\|fusing from the start" b2.log; do sleep 0.2; done
t3=$(date +%s.%N)
until idle $run/fusion-b; do sleep 1; done
t4=$(date +%s.%N)
kill $pid; wait $pid || true
echo "b: restarted, read its checkpoint after $(echo "$t3 - $t2" | bc) s, at the end after $(echo "$t4 - $t2" | bc) s"
grep "going on from a checkpoint" b2.log || true

echo "== the same files?"
diff -r -q -x fusion.json -x checkpoints -x 'trust-state*' "$dir/$run/fusion-a" "$dir/$run/fusion-b" && echo "yes: $(find "$dir/$run/fusion-a" -type f | wc -l) files"
