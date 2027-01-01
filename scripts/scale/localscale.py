#!/usr/bin/env python3
"""Replicas of the fusion as local processes, scaled on the backlog.

Where Kubernetes cannot run, this does what the Deployment and KEDA would: it
starts a simulator that runs as fast as it can, a tracker beside it, and
replicas of `fusion run -cells`, and every 10 s reads /backlog from a replica
and sets the number of replicas to ceil(behind_s_sum / target), between min
and max, going down only after a whole window of asking for fewer. A replica
that goes is stopped with SIGTERM, as a pod is; one is killed with SIGKILL
once, as a pod that dies. It writes what it saw as CSV on standard output.

    scripts/scale/localscale.py runs/scale-live > scale.csv

Needs fusion, tracker and sim on the PATH and S3_* and AWS_* set.
"""
import json, math, os, signal, subprocess, sys, time, urllib.request

run = sys.argv[1]
target, lo, hi, window = 600.0, 1, 3, 60
kill_after = 240  # seconds after the start: kill one replica hard
cells, area = "2x2", "21,29,38,42"
env = dict(os.environ, GOMAXPROCS="1")
logs = os.environ.get("LOGS", ".")

def spawn(name, args):
    f = open(os.path.join(logs, name + ".log"), "ab")
    return subprocess.Popen(["nice", "-n", "10"] + args, stdout=f, stderr=f, env=env)

sim = spawn("sim", ["sim", "hifi", "-run", run, "-seed", "12", "-duration", "3h", "-speed", "0", "-tasking", "http://localhost:1"])
tracker = spawn("tracker", ["tracker", "feeds", "-feeds", "mti", "-features", "none", "-in", run + "/in", "-out", run + "/kinematic"])
replicas = {}  # name -> (process, port)
seq = 0

def start():
    global seq
    seq += 1
    name, port = "r%d" % seq, 9300 + seq
    p = spawn(name, ["fusion", "run", "-in", run + "/in", "-tracks", run + "/kinematic", "-out", run + "/fusion",
                     "-cells", cells, "-area", area, "-replica", name, "-metrics", ":%d" % port,
                     "-checkpoint-every", "3", "-trust-state", run + "/trust.json", "-trust-fresh"])
    replicas[name] = (p, port)

def backlog():
    for name, (p, port) in sorted(replicas.items()):
        try:
            with urllib.request.urlopen("http://localhost:%d/backlog" % port, timeout=5) as r:
                return json.load(r)
        except Exception:
            continue
    return None

start()
began, low_since, killed = time.time(), None, False
print("t,replicas,behind_s_sum,behind_s_max,waiting_files,unowned_cells,desired,sim_running,event", flush=True)
while True:
    time.sleep(10)
    now = time.time() - began
    event = ""
    for name, (p, port) in list(replicas.items()):
        if p.poll() is not None:
            del replicas[name]
            event += "%s ended %s;" % (name, p.returncode)
    b = backlog()
    if b is None:
        print("%.0f,%d,,,,,,%d,%s" % (now, len(replicas), sim.poll() is None, event + "no answer"), flush=True)
        if not replicas:
            start()
        continue
    want = min(hi, max(lo, math.ceil(b["behind_s_sum"] / target)))
    if not killed and now > kill_after and len(replicas) > 1:
        name = sorted(replicas)[0]
        replicas[name][0].send_signal(signal.SIGKILL)
        replicas[name][0].wait()
        del replicas[name]
        killed = True
        event += "killed %s;" % name
    if want > len(replicas):
        while len(replicas) < want:
            start()
        event += "out to %d;" % want
        low_since = None
    elif want < len(replicas):
        low_since = low_since or now
        if now - low_since >= window:
            name = sorted(replicas)[-1]
            replicas[name][0].send_signal(signal.SIGTERM)
            event += "in: stopping %s;" % name
            low_since = None
    else:
        low_since = None
    print("%.0f,%d,%.0f,%.0f,%d,%d,%d,%d,%s" % (now, len(replicas), b["behind_s_sum"], b["behind_s_max"], b["waiting_files"],
                                                b["unowned_cells"], want, sim.poll() is None, event), flush=True)
    # Done: the simulator has ended, nothing is behind, and one replica is left.
    if sim.poll() is not None and b["behind_s_sum"] < 60 and b["unowned_cells"] == 0 and len(replicas) == lo and now > kill_after + 120:
        break
for name, (p, port) in replicas.items():
    p.send_signal(signal.SIGTERM)
for name, (p, port) in replicas.items():
    p.wait()
tracker.send_signal(signal.SIGTERM)
tracker.wait()
