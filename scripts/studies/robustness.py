#!/usr/bin/env python3
"""The robustness study: the same simulated hours with the feeds made worse on
purpose, each scored with and without trust in the feeds.

    scripts/studies/robustness.py --sim /tmp/sim --fusion /tmp/fusion --work /tmp/study

The simulator (cmd/sim of multi-int-sim) and the fusion tool (cmd/fusion here)
are built by the caller. S3 is reached as the two tools reach it, by their usual
environment. Each scenario is generated once and scored from its recording, so a
run that is started again goes on where it stopped.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time

LIES = ("false_position", "copied_id", "id_change", "false_type")
LATE = ("signals", "imagery", "classification", "self_reports")


def late(factor):
    return {f: {"delay_factor": factor} for f in LATE}


def off(*feeds):
    return {f: {"off": True} for f in feeds}


def scenarios():
    """Name, what differs from a clean run, and what to measure."""
    out = {}

    def add(name, group, label, quality=None, lies=None, both=True, past=False):
        out[name] = dict(group=group, label=label, quality=quality or {}, lies=lies or {}, both=both, past=past)

    add("clean", "base", "nothing made worse", past=True)
    for kind, short in zip(LIES, ("fp", "ci", "ic", "ft")):
        for share in (0.05, 0.2):
            add(f"{short}{int(share * 100):02d}", "lies", f"{kind} {share:.0%}", lies={kind: share})
    for share in (0.01, 0.05, 0.2):
        add(f"all{int(share * 100):02d}", "lies", f"all four kinds {share:.0%} each", lies={k: share for k in LIES})
    add("classifiers", "other", "classifiers sure and wrong",
        quality={"classification": {"overconfidence": 3, "wrong": 0.3}, "signals": {"wrong": 0.2}})
    add("offsets", "other", "sensors off by a constant",
        quality={"mti": {"sensor_offset_m": 100}, "signals": {"offset_m": [900, -600]}, "imagery": {"sensor_offset_m": 100}})
    add("everything", "other", "all of it at once", quality={
        "mti": {"drop": 0.05, "delay_jitter": "8s", "sensor_offset_m": 40},
        "signals": {"offset_m": [900, -600], "wrong": 0.2},
        "imagery": {"sensor_offset_m": 30, "delay_factor": 1.5},
        "classification": {"overconfidence": 3, "wrong": 0.15},
        "self_reports": {"drop": 0.1, "delay_factor": 3, "delay_jitter": "30s", "outages": [{"from": "40m", "to": "55m"}]},
    }, lies={"false_position": 0.1, "copied_id": 0.05, "id_change": 0.1, "false_type": 0.15})
    add("lat-none", "delay", "late feeds arrive at once", quality=late(0.001), both=False, past=True)
    add("lat-x3", "delay", "late feeds 3 times later", quality=late(3), both=False, past=True)
    add("lat-x8", "delay", "late feeds 8 times later", quality=late(8), both=False, past=True)
    add("radar-late", "delay", "radar 30 to 90 s later, out of order",
        quality={"mti": {"delay_add": "30s", "delay_jitter": "60s"}}, both=False, past=True)
    add("no-reports", "missing", "no self reports", quality=off("self_reports"), both=False)
    add("no-signals", "missing", "no signals", quality=off("signals"), both=False)
    add("no-imagery", "missing", "no imagery or classifier", quality=off("imagery", "classification"), both=False)
    add("radar-only", "missing", "radar alone", quality=off("self_reports", "signals", "imagery", "classification"), both=False)
    add("gaps", "missing", "a fifth of radar lost, an hour without reports and signals", both=False, quality={
        "mti": {"drop": 0.2},
        "self_reports": {"outages": [{"from": "40m", "to": "100m"}]},
        "signals": {"outages": [{"from": "40m", "to": "100m"}]},
    })
    return out


def yaml(v, indent=0):
    """Writes the settings, which are only dictionaries, lists, numbers and words."""
    pad = "  " * indent
    if isinstance(v, dict):
        lines = []
        for k, x in v.items():
            if isinstance(x, dict) or (isinstance(x, list) and x and isinstance(x[0], dict)):
                lines.append(f"{pad}{k}:\n{yaml(x, indent + 1)}")
            else:
                lines.append(f"{pad}{k}: {yaml(x)}\n")
        return "".join(lines)
    if isinstance(v, list):
        if v and isinstance(v[0], dict):
            return "".join(f"{pad}- " + yaml(x, indent + 1).lstrip() for x in v)
        return "[" + ", ".join(yaml(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


lock = threading.Lock()


def say(text):
    with lock:
        print(time.strftime("%H:%M:%S"), text, flush=True)


def run(cmd, log):
    with open(log, "w") as f:
        began = time.time()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)} ended with {p.returncode}; see {log}")
    return time.time() - began


def generate(a, name, s):
    rec = os.path.join(a.work, f"{name}.gob.zst")
    if os.path.exists(rec):
        return rec
    config = {"start": "2027-01-04T07:00:00Z", "imagery": {"median_delay": "54m"}}
    if s["quality"]:
        config["quality"] = s["quality"]
    if s["lies"]:
        config["lies"] = s["lies"]
    cfg = os.path.join(a.work, f"{name}.yaml")
    with open(cfg, "w") as f:
        f.write(yaml(config))
    prefix = f"{a.prefix}-{name}"
    t1 = run([a.sim, "hifi", "-config", cfg, "-run", prefix, "-seed", str(a.seed), "-duration", a.duration, "-speed", "0", "-fresh"],
             os.path.join(a.work, f"{name}-sim.log"))
    t2 = run([a.fusion, "record", "-run", prefix, "-o", rec + ".part"], os.path.join(a.work, f"{name}-record.log"))
    os.replace(rec + ".part", rec)
    if a.s3_data:  # the files of the run are in the recording now
        shutil.rmtree(os.path.join(a.s3_data, prefix), ignore_errors=True)
    say(f"{name}: simulated in {t1:.0f} s, recorded in {t2:.0f} s")
    return rec


def score(a, name, s, rec, trust):
    out = os.path.join(a.work, "results", f"{name}-{'trust' if trust else 'notrust'}.json")
    if os.path.exists(out):
        return
    cmd = [a.fusion, "eval", "-i", rec, "-brief", "-name", name, "-o", out + ".part", f"-trust-feeds={'true' if trust else 'false'}"]
    if s["past"]:
        cmd.append("-past")
    t = run(cmd, out.replace(".json", ".log"))
    os.replace(out + ".part", out)
    say(f"{name}: scored {'with' if trust else 'without'} trust in {t:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", required=True, help="the simulator")
    p.add_argument("--fusion", required=True, help="the fusion tool")
    p.add_argument("--work", required=True, help="folder for recordings and results")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--prefix", default="runs/st", help="the runs go to the bucket as <prefix>-<scenario>")
    p.add_argument("--duration", default="4h")
    p.add_argument("--jobs", type=int, default=3, help="scorings at a time")
    p.add_argument("--only", help="scenarios to run, separated by commas")
    p.add_argument("--no-score", action="store_true", help="only generate and record the scenarios")
    p.add_argument("--no-generate", action="store_true", help="only score what has been recorded")
    p.add_argument("--s3-data", default=os.environ.get("STUDY_S3_DATA"),
                   help="folder of the bucket if it is on this machine: runs are deleted once recorded")
    a = p.parse_args()
    os.makedirs(os.path.join(a.work, "results"), exist_ok=True)
    todo = scenarios()
    if a.only:
        todo = {k: todo[k] for k in a.only.split(",")}
    with open(os.path.join(a.work, "scenarios.json"), "w") as f:
        json.dump(todo, f, indent=1)
    failed = []
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        jobs = []
        for name, s in todo.items():
            if a.no_generate and not os.path.exists(os.path.join(a.work, f"{name}.gob.zst")):
                continue
            try:
                rec = generate(a, name, s)
            except Exception as e:  # the others are still worth having
                say(f"{name}: {e}")
                failed.append(name)
                continue
            if a.no_score:
                continue
            for trust in (True, False) if s["both"] else (True,):
                jobs.append((name, pool.submit(score, a, name, s, rec, trust)))
        for name, j in jobs:
            try:
                j.result()
            except Exception as e:
                say(f"{name}: {e}")
                failed.append(name)
    say(f"done; failed: {sorted(set(failed)) or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
