#!/usr/bin/env python3
"""Convert TGSIM I-90/I-94 (moving) trajectories to the NGSIM column layout.

TGSIM (FHWA Third Generation Simulation, data.transportation.gov 6a6e-vfvi) has
10 Hz Kalman-filtered positions in metres in a site frame, lane, speed and
acceleration, but no lateral offset or space headway.  The segment is nearly
straight (in each run one principal axis carries >98% of the position
variance), so:

  * longitudinal position s = projection on the road axis, lateral = the
    perpendicular coordinate relative to the local road centre (Local_Y / Local_X);
  * travel direction per vehicle = sign of its mean ds/dt;
  * Space_Headway = front-to-front gap to the nearest vehicle ahead in the same
    lane, direction, recording run and time step (0 when there is none, which
    the loader's leader filter drops, as in NGSIM).

Vehicle ids are made unique across the four recording runs, and time becomes
milliseconds so the NGSIM loader's 100 ms contiguity test applies unchanged.
Units stay SI (the loader fits one scaler per dataset).

  python experiments/tgsim_prepare.py IN.csv OUT.csv
"""
import sys

import numpy as np
import pandas as pd


def main(src, dst):
    d = pd.read_csv(src, usecols=["ID", "time", "xloc_kf", "yloc_kf", "lane_kf",
                                  "speed_kf", "acceleration_kf", "run_index"])
    # Each recording run has its own site frame: project run by run.  The road
    # bends over 2.5 km, so lateral position is taken relative to the local
    # road centre (median lateral coordinate in a 20 m bin of s), and oriented
    # so that it decreases from lane 1 to lane 6 in every run.
    d["s"] = 0.0
    d["lat"] = 0.0
    share = []
    for r, g in d.groupby("run_index"):
        X = g[["xloc_kf", "yloc_kf"]].to_numpy()
        mu = X.mean(0)
        _, sv, vt = np.linalg.svd(X[::20] - mu, full_matrices=False)
        share.append(sv[0] ** 2 / (sv ** 2).sum())
        sr, lr = (X - mu) @ vt[0], (X - mu) @ vt[1]
        lr = lr - pd.Series(lr).groupby(np.floor(sr / 20.0)).transform("median").to_numpy()
        if np.corrcoef(g["lane_kf"], lr)[0, 1] > 0:
            lr = -lr
        d.loc[g.index, "s"] = sr
        d.loc[g.index, "lat"] = lr
    d["veh"] = d["run_index"] * 100000 + d["ID"]
    d["t_ms"] = np.round(d["time"] * 10).astype(np.int64) * 100
    d = d.drop_duplicates(["veh", "t_ms"]).sort_values(["veh", "t_ms"])

    sgn = d.groupby("veh")["s"].agg(lambda s: np.sign(s.iloc[-1] - s.iloc[0]) or 1.0)
    d["dir"] = d["veh"].map(sgn)
    d["fwd"] = d["s"] * d["dir"]                  # increases along travel

    d = d.sort_values(["run_index", "t_ms", "lane_kf", "dir", "fwd"])
    grp = [d["run_index"], d["t_ms"], d["lane_kf"], d["dir"]]
    nxt = d.groupby(grp, sort=False)["fwd"].shift(-1)
    d["spacing"] = (nxt - d["fwd"]).fillna(0.0)

    out = pd.DataFrame({
        "Vehicle_ID": d["veh"], "Frame_ID": d["t_ms"] // 100, "Global_Time": d["t_ms"]
        + d["run_index"].astype(np.int64) * 10_000_000,
        "Local_X": d["lat"], "Local_Y": d["s"], "v_Vel": d["speed_kf"],
        "v_Acc": d["acceleration_kf"], "Lane_ID": d["lane_kf"],
        "Space_Headway": d["spacing"], "Location": "tgsim"})
    out.to_csv(dst, index=False)
    print(f"wrote {dst}: {len(out)} rows, {out.Vehicle_ID.nunique()} vehicles, "
          f"{(out.Space_Headway > 0).mean():.0%} with a leader; "
          f"road-axis variance share per run {np.round(share, 3).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
