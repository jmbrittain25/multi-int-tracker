#!/usr/bin/env python3
"""The multi-look study: recordings at several rates of false alarms, each read
by the readers of many looks, alone (the harness) and in the fusion behind the
MHT, with the cost of both.

    scripts/studies/multilook.py --fusion /tmp/fusion --work /tmp/ml \\
        --multilook off,stub,classic,learned --fit \\
        /home/user/work/n0.1s3.gob.zst /home/user/work/n0.1s7.gob.zst ...

For each recording, in this order:

  1. fusion looks: the looks as arrays, and how long the MHT took;
  2. scripts/multilook/groups.py: groups of looks and pairs of groups;
  3. fusion multilook, the harness, for each reader, and scripts/multilook/score.py
     over what they said, if the fusion tool has it (--harness says how it is
     called);
  4. fusion eval -tracker-kind mht -multilook <x> for each reader named.

With --fit, the weights of each reader are fitted (fusion learn-multi) on the
recording of seed 3 at the same rate of noise, and used on both seeds; seed 3
is then the training set, seed 7 the test. Names of recordings tell the rate and
seed: n<rate>s<seed> (n10s7 is ten false alarms for each true detection,
seed 7), dev<seed> is the rate of today's simulator (about 5 %).

Everything ends up in <work>/multilook.json. A step whose output exists is not
run again, so a study that was stopped goes on where it was.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(cmd, log, env=None):
    with open(log, "w") as f:
        began = time.time()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)} ended with {p.returncode}; see {log}")
    return time.time() - began


def parse_name(path):
    """Name, rate of noise and seed of a recording, by its file name."""
    name = os.path.basename(path).split(".gob")[0]
    m = re.fullmatch(r"n([0-9.]+)s(\d+)", name)
    if m:
        return name, float(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"dev(\d+)", name)
    if m:
        return name, 0.05, int(m.group(1))
    return name, None, None


def has_harness(a):
    p = subprocess.run([a.fusion, "multilook", "-h"], capture_output=True, text=True)
    return "usage: fusion" not in (p.stdout + p.stderr).split("\n")[0]


def eval_summary(path, log):
    """The numbers that the study compares, from what fusion eval wrote."""
    with open(path) as f:
        r = json.load(f)
    fused, tr = r["Fused"], r["Tracker"]
    out = {
        "identity_f1": fused["F1"], "purity": fused["Purity"], "ids_per_entity": fused["PerEntity"],
        "tracker_f1": tr["F1"], "tracker_purity": tr["Purity"],
        "pieces_f1": r["Pieces"]["F1"],
        "class_top": r["Class"]["Top"], "class_log": r["Class"]["Log"], "length_error": r["Class"]["Size"],
        "noise": r.get("Noise", {}), "multilook": r.get("MultiLook", ""), "weights": r.get("MultiWeights"),
        "cost": r.get("MultiCost"), "seconds": r["Seconds"], "hours": r["Hours"],
        "groups": {g: {"f1": x["F1"], "purity": x["Purity"]} for g, x in r.get("FusedGroups", {}).items()},
    }
    # The time of each hour of the replay, from the log; the first holds the MHT.
    hours = []
    with open(log) as f:
        for line in f:
            m = re.search(r": hour (\d+) after (\d+) s", line)
            if m:
                hours.append(float(m.group(2)))
    out["fusion_seconds_by_hour"] = [b - a for a, b in zip([0.0] + hours, hours)]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="+", help="recordings (.gob.zst)")
    p.add_argument("--fusion", required=True, help="the fusion tool, built with the readers of many looks")
    p.add_argument("--work", required=True, help="folder for arrays, groups, results and logs")
    p.add_argument("--multilook", default="off,stub", help="readers to use in the fusion, separated by commas; off for none")
    p.add_argument("--fit", action="store_true", help="fit the weights of each reader on seed 3 at the same rate of noise")
    p.add_argument("--hours", type=float, default=6, help="hours of each recording to use")
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--harness", default="multilook -looks {looks} -groups {groups} -x {x} -o {out}",
                   help="how the harness of the fusion tool is called; {looks}, {groups}, {x} and {out} are filled in")
    p.add_argument("--groups-script", default=os.path.join(here, "..", "multilook", "groups.py"))
    p.add_argument("--score-script", default=os.path.join(here, "..", "multilook", "score.py"))
    p.add_argument("--procs", default="2", help="GOMAXPROCS for the fusion tool")
    p.add_argument("--only-eval", action="store_true", help="skip the arrays, groups and harness")
    a = p.parse_args()
    os.makedirs(os.path.join(a.work, "results"), exist_ok=True)
    os.makedirs(os.path.join(a.work, "learned"), exist_ok=True)
    env = dict(os.environ, GOMAXPROCS=a.procs)
    readers = a.multilook.split(",")
    harness = not a.only_eval and has_harness(a)
    if not harness and not a.only_eval:
        say("the fusion tool has no harness (fusion multilook): skipped")
    recs = sorted(a.recordings, key=lambda r: (parse_name(r)[2] != 3, r))  # seed 3 first, to fit on it
    study_path = os.path.join(a.work, "multilook.json")
    study = {}
    if os.path.exists(study_path):
        with open(study_path) as f:
            study = json.load(f)
    study.setdefault("recordings", {})
    study["readers"], study["hours"] = readers, a.hours
    failed = []

    def save():
        with open(study_path + ".part", "w") as f:
            json.dump(study, f, indent=1)
        os.replace(study_path + ".part", study_path)

    for rec in recs:
        name, rate, seed = parse_name(rec)
        s = study["recordings"].setdefault(name, {})
        s.update(path=rec, noise_ratio=rate, seed=seed, role={3: "train", 7: "test"}.get(seed, "other"))
        w = lambda *x: os.path.join(a.work, *x)  # noqa: E731
        try:
            if not a.only_eval:
                looks, groups = w(f"{name}.npz"), w(f"{name}-groups.npz")
                if not os.path.exists(looks):
                    t = run([a.fusion, "looks", "-i", rec, "-hours", str(a.hours), "-tracker", "mht", "-o", looks + ".part.npz"],
                            w(f"{name}-looks.log"), env)
                    os.replace(looks + ".part.npz", looks)
                    say(f"{name}: looks in {t:.0f} s")
                with open(w(f"{name}-looks.log")) as f:
                    m = re.search(r"mht: (\d+) points in (\d+) s", f.read())
                if m:
                    s["mht_points"], s["mht_seconds"] = int(m.group(1)), float(m.group(2))
                    s["mht_seconds_per_hour"] = float(m.group(2)) / a.hours
                if not os.path.exists(groups):
                    t = run([sys.executable, a.groups_script, looks, groups], w(f"{name}-groups.log"))
                    say(f"{name}: groups in {t:.0f} s")
                if harness:
                    preds = []
                    for x in readers:
                        if x == "off":
                            continue
                        out = w("results", f"{name}-harness-{x}.npz")
                        if not os.path.exists(out):
                            cmd = [a.fusion] + a.harness.format(looks=looks, groups=groups, x=x, out=out + ".part.npz").split()
                            t = run(cmd, w(f"{name}-harness-{x}.log"), env)
                            os.replace(out + ".part.npz", out)
                            s.setdefault("harness_seconds", {})[x] = t
                            say(f"{name}: harness with {x} in {t:.0f} s")
                        preds.append(f"{x}={out}")
                    scored = w("results", f"{name}-harness", "score.json")
                    if preds and not os.path.exists(scored):
                        run([sys.executable, a.score_script, looks, groups, os.path.dirname(scored)] + preds, w(f"{name}-score.log"))
                    if os.path.exists(scored):
                        with open(scored) as f:
                            s["harness"] = json.load(f)
            for x in readers:
                out, log = w("results", f"{name}-{x}.json"), w(f"{name}-{x}.log")
                extra = []
                if x != "off" and a.fit and rate is not None:
                    learned = w("learned", f"n{rate:g}-{x}.json")
                    if not os.path.exists(learned):
                        train = [r for r in recs if parse_name(r)[1] == rate and parse_name(r)[2] == 3]
                        if not train:
                            raise RuntimeError(f"no recording of seed 3 at noise {rate:g} to fit {x} on")
                        t = run([a.fusion, "learn-multi", "-i", train[0], "-hours", str(a.hours), "-multilook", x,
                                 "-o", learned + ".part"], w("learned", f"n{rate:g}-{x}.log"), env)
                        os.replace(learned + ".part", learned)
                        say(f"{x}: fitted on {parse_name(train[0])[0]} in {t:.0f} s")
                    extra = ["-learned", learned]
                    with open(learned) as f:
                        s.setdefault("fitted", {})[x] = json.load(f).get("multi", {}).get(x)
                if not os.path.exists(out):
                    t = run([a.fusion, "eval", "-i", rec, "-hours", str(a.hours), "-brief", "-tracker-kind", "mht",
                             "-multilook", x, "-name", f"{name}-{x}", "-o", out + ".part"] + extra, log, env)
                    os.replace(out + ".part", out)
                    say(f"{name}: eval with {x} in {t:.0f} s")
                s.setdefault("eval", {})[x] = eval_summary(out, log)
        except Exception as e:  # the others are still worth having
            say(f"{name}: {e}")
            failed.append(name)
        save()
    say(f"done; failed: {sorted(set(failed)) or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
