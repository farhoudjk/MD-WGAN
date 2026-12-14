"""Replay recorded training rounds over the ns-3 IEEE 802.11p stack.

For every result JSON, build a trace of what the run actually exchanged --
per RSU and round: the active vehicles, the direction of each message, and the
number of synchronisation steps -- and replay it with scratch/mdwgan-replay.cc.
The analytical latency the harness logged is kept alongside for comparison.

Every message carries the generator parameters plus protocol overhead
(`PAYLOAD` bytes, identical for all methods since they share the backbone).
Steps are recovered from the logged traffic:
    traffic = overhead * PAYLOAD * steps * (n_down + n_up).

Usage (from mdwgan/):
    python experiments/ns3_replay.py --runs runs/sota runs/adaptive \
        "scalability results/runs/scale_pool" "scalability results/runs/scale_rsu" \
        --out ns3_replay --every 5 --workers 14
"""
import argparse
import csv
import glob
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

NS3_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
OVERHEAD = 1.08
PAYLOAD = 177245          # bytes per message (generator params * 4 B * 1.08)


def build_trace(rec_json, every, rng):
    """Rows (rsu, round, steps, down, up) plus the analytical latency per row."""
    j = json.load(open(rec_json))
    cfg = j["config"]
    rows = []
    # Baselines label every RSU's record generator 0; within a round the
    # records come in RSU order, so the occurrence index is the RSU.
    seen = {}
    for r in j["rounds"]:
        occ = seen.get(r["round"], 0)
        seen[r["round"]] = occ + 1
        gid = int(r["generator"]) if cfg["method"] == "mdwgan" else occ
        if r["round"] % every:
            continue
        subset = [int(x) for x in r["subset"]]
        if cfg["method"] == "early-update-mdgan":
            # Uplink only from critics whose loss improved; downlink to all K
            # only when the generator improved (core/baselines.py).
            n_up = int(r.get("n_uplink", 0))
            up = sorted(rng.choice(subset, size=n_up, replace=False).tolist()) if n_up else []
            down = subset if r.get("g_broadcast") else []
        else:
            down = up = subset
        n_msg = len(down) + len(up)
        if n_msg == 0 or r["network_traffic"] <= 0:
            continue
        steps = r["network_traffic"] / (OVERHEAD * PAYLOAD * n_msg)
        rows.append({"rsu": gid, "round": int(r["round"]),
                     "steps": max(1, int(round(steps))), "steps_exact": steps,
                     "down": down, "up": up,
                     "analytic_comm": r["comm_latency"],
                     "traffic": r["network_traffic"]})
    return cfg, rows


def run_one(path, out_dir, every, extra):
    name = os.path.splitext(os.path.basename(path))[0]
    suite = os.path.basename(os.path.dirname(path))
    d = os.path.join(out_dir, suite)
    os.makedirs(d, exist_ok=True)
    res = os.path.join(d, name + ".csv")
    meta = os.path.join(d, name + ".trace.json")
    if os.path.exists(res) and os.path.getsize(res) > 0 and os.path.exists(meta):
        return name, "skip"
    cfg, rows = build_trace(path, every, np.random.default_rng(cfg_seed(path)))
    tr = os.path.join(d, name + ".trace.csv")
    with open(tr, "w") as f:
        f.write("rsu,round,steps,down,up\n")
        for r in rows:
            f.write(f"{r['rsu']},{r['round']},{r['steps']},"
                    f"{' '.join(map(str, r['down']))},{' '.join(map(str, r['up']))}\n")
    binary = os.path.join(NS3_DIR, "build/scratch/ns3.43-mdwgan-replay-default")
    cmd = [binary, f"--trace={tr}", f"--out={res}.tmp",
           f"--nRsu={cfg['n_generators']}", f"--pool={cfg['disc_per_gen']}",
           f"--payload={PAYLOAD}", f"--seed={int(cfg['seed']) + 1}", *extra]
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(NS3_DIR, "build/lib"))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return name, "FAIL " + p.stderr[-400:]
    os.replace(res + ".tmp", res)
    json.dump({"source": path, "method": cfg["method"], "name": cfg.get("name", name),
               "seed": cfg["seed"], "n_generators": cfg["n_generators"],
               "pool": cfg["disc_per_gen"], "rows": rows}, open(meta, "w"))
    return name, "ok"


def cfg_seed(path):
    return int(json.load(open(path))["config"]["seed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="ns3_replay")
    ap.add_argument("--every", type=int, default=5, help="replay every n-th round")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--match", default="", help="only run files whose name contains this")
    # Unrecognised --options (after --extra) are passed through to mdwgan-replay.
    ap.add_argument("--extra", action="store_true", help="pass remaining options to ns-3")
    a, passthru = ap.parse_known_args()
    a.extra = passthru
    files = sorted(f for d in a.runs for f in glob.glob(os.path.join(d, "*.json")))
    if a.match:
        files = [f for f in files if any(m in os.path.basename(f) for m in a.match.split(","))]
    if a.limit:
        files = files[:a.limit]
    print(f"{len(files)} runs", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for name, st in ex.map(lambda f: run_one(f, a.out, a.every, a.extra), files):
            done += 1
            print(f"[{done}/{len(files)}] {name}: {st}", flush=True)


if __name__ == "__main__":
    main()
