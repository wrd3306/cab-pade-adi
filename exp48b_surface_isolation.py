# -*- coding: utf-8 -*-
"""exp48b -- isolating staircase error: staircase minus sub-cell on the same grid.

The error of either surface scheme against the fine reference contains the
common vertical-resolution error of the march, which can cancel the
staircase's surface-offset error (and even make the staircase look better on a
single grid).  The isolating measure of the surface treatment is the
difference between the two surface schemes on the SAME grid, where the range
discretisation, the vertical resolution and the upper closure cancel.  This
script computes that difference at constant theta = 0.25 and 0.5 over the four
grids of exp48, and over the theta envelope at dz = 0.1.

Output: data/exp48b_surface_isolation.json.
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp48_theta_convergence as E

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp48b_surface_isolation.json")


def pair(dz, zs):
    u_c, _ = E.run(dz, "cutcell", zs)
    u_s, _ = E.run(dz, "staircase", zs)
    j0 = int(np.ceil(zs / dz + 1e-9))
    ref = u_c[0, j0:]
    diff = u_s[0, j0:] - ref
    return {"dz": float(dz), "zs_m": float(zs),
            "theta": float(zs / dz - np.floor(zs / dz)),
            "surface_offset_m": float(round(zs / dz) * dz - zs),
            "rel_L2": float(np.linalg.norm(diff) / np.linalg.norm(ref))}


def main():
    t0 = time.time()
    out = {"config": {"k0": E.K0, "Zmax_m": E.ZMAX, "dx_m": E.DXs,
                      "range_m": E.RANGE, "dz_list": E.DZS,
                      "theta_list": E.THETAS,
                      "note": "relative L2 of (staircase - sub-cell) on the "
                              "same grid, nodes above the surface"},
           "fixed_theta": {}, "envelope_dz0p1": {}, "wall_s": {}}
    for th in E.THETAS:
        rows = []
        for dz in E.DZS:
            n = int(round(3.65 / dz))
            zs = (n + th) * dz
            rec = pair(dz, zs)
            rows.append(rec)
            print(f"theta={th} dz={dz:5g} offset={rec['surface_offset_m']:+.4f} "
                  f"stair-vs-cut relL2={rec['rel_L2']:.4f}", flush=True)
        dzv = np.array([r["dz"] for r in rows])
        ev = np.array([r["rel_L2"] for r in rows])
        fit = float(np.polyfit(np.log(dzv), np.log(ev), 1)[0])
        orders = [float(np.log2(rows[k]["rel_L2"] / rows[k + 1]["rel_L2"]))
                  for k in range(len(rows) - 1)]
        out["fixed_theta"][str(th)] = {"rows": rows, "orders": orders,
                                       "fit": fit}
        print(f"  theta={th}: orders {orders}, fit {fit:.2f}", flush=True)

    print("envelope at dz=0.1", flush=True)
    rows = []
    for th in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
        zs = (37 + th) * 0.1
        rec = pair(0.1, zs)
        rows.append(rec)
        print(f"  theta={th:.2f} offset={rec['surface_offset_m']:+.4f} "
              f"stair-vs-cut={rec['rel_L2']:.4f}", flush=True)
    out["envelope_dz0p1"] = {"rows": rows,
                             "min": min(r["rel_L2"] for r in rows),
                             "max": max(r["rel_L2"] for r in rows)}
    out["wall_s"]["total"] = time.time() - t0
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
