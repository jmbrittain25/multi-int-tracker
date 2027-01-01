#!/usr/bin/env python3
"""How often a radar has to look: the same simulated half hour over one area
with a notional radar that looks at every place there once every N seconds,
scored for the tracker alone.

    scripts/studies/revisit.py --sim /tmp/sim --fusion /tmp/fusion --work /tmp/revisit

The radar is the simulator's mti.persistent setting, not a model of a real
sensor. S3 is reached by the tools' usual environment.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

# South Cyprus: a port town, an airport, roads and shipping lanes.
REGION = (32.4, 34.2, 34.6, 35.4)
EVERY = (1, 2, 5, 10, 20, 30, 60, 120, 300)


def config(every, start, duration):
    west, south, east, north = REGION
    return f"""start: {start}
duration: {duration}
truth_every: 2s
mti:
  region: [[{west}, {south}], [{east}, {south}], [{east}, {north}], [{west}, {north}]]
  persistent:
    every: {every}s
quality:
  signals: {{off: true}}
  imagery: {{off: true}}
  classification: {{off: true}}
  self_reports: {{off: true}}
"""


def run(cmd, log):
    with open(log, "w") as f:
        began = time.time()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)} ended with {p.returncode}; see {log}")
    return time.time() - began


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--start", default="2027-01-04T08:00:00Z")
    p.add_argument("--duration", default="30m")
    p.add_argument("--every", help="seconds, separated by commas")
    p.add_argument("--s3-data", default=os.environ.get("STUDY_S3_DATA"),
                   help="folder of the bucket if it is on this machine: runs are deleted once scored")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    values = [int(x) for x in a.every.split(",")] if a.every else EVERY
    failed = []
    for every in values:
        name = f"revisit-{every:03d}"
        out = os.path.join(a.work, f"{name}.json")
        if os.path.exists(out):
            continue
        cfg = os.path.join(a.work, f"{name}.yaml")
        with open(cfg, "w") as f:
            f.write(config(every, a.start, a.duration))
        prefix = f"runs/st-{name}"
        try:
            t1 = run([a.sim, "hifi", "-config", cfg, "-run", prefix, "-seed", str(a.seed), "-speed", "0", "-fresh"],
                     os.path.join(a.work, f"{name}-sim.log"))
            region = ",".join(str(v) for v in REGION)
            t2 = run([a.fusion, "revisit", "-run", prefix, "-every", f"{every}s", "-region", region, "-o", out + ".part"],
                     os.path.join(a.work, f"{name}.log"))
            os.replace(out + ".part", out)
            print(time.strftime("%H:%M:%S"), f"every {every} s: simulated in {t1:.0f} s, scored in {t2:.0f} s", flush=True)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"every {every} s: {e}", flush=True)
            failed.append(every)
        if a.s3_data:
            shutil.rmtree(os.path.join(a.s3_data, prefix), ignore_errors=True)
    print("done; failed:", failed or "none")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
