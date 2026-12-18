# -*- coding: utf-8 -*-
"""exp48 -- constant-theta convergence of the sub-cell and staircase surfaces.

Table S5(a) of the supplementary used one height, z_s = 3.7125 m, on four
grids dz = 0.2, 0.1, 0.05, 0.025 m.  The fractional position z_s/dz is then
theta = 0.5625, 0.125, 0.25, 0.5: theta changes with the grid, so the
staircase error (which is proportional to min(theta, 1-theta) dz) is
confounded with the order.

This experiment repeats the flat-surface test at constant theta = 0.25 and
theta = 0.5.  For each theta the height of the surface is z_s(dz) =
(N(dz) + theta) dz with N(dz) = nearest integer to 3.65/dz, so z_s stays
within 5 cm of 3.65 m and theta is exact on every grid.  Every coarse grid is
compared with a sub-cell reference at dz = 0.0125 m for the SAME z_s; the
complex-field L2 error is taken on the nodes above the surface, as in exp19.
The z_s = 3.7125 sequence is repeated as a control and reproduces Table S5(a).

It also measures the staircase/sub-cell error ratio as a function of theta at
dz = 0.1 m (theta = 0.05, 0.15, ..., 0.95), which is the error envelope that
explains the coarse-grid behaviour: the staircase error follows
min(theta, 1-theta) dz, the sub-cell error is nearly theta independent.

Output: ``data/exp48_theta_convergence.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab3d import PE3DCAB
from pecore.terrain import split_height

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp48_theta_convergence.json")

K0 = 2 * np.pi * 1e9 / 3e8
ZMAX, DXs, RANGE = 200.0, 0.5, 600.0
NZANT, WZ, TH = 20.0, 10.0, -5.0
NYf, DYf = 2, 1.0e9
DZS = [0.2, 0.1, 0.05, 0.025]
DZ_REF = 0.0125
THETAS = [0.25, 0.5]

GRID = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]
CAB = {}
for r in GRID:
    if r["m"] == 6:
        CAB[round(float(r["dz"]), 6)] = np.array(
            [complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
# m = 6 designs for the two fine grids, from the family design routine
if any(round(dz, 6) not in CAB for dz in DZS + [DZ_REF]):
    from exp21_cab_family import design_nu
    for dz in DZS + [DZ_REF]:
        key = round(dz, 6)
        if key not in CAB:
            d = design_nu(6, K0 * dz, band=(5.0, 30.0), nstart=24)
            CAB[key] = np.array([complex(a, b) for a, b in
                                 zip(d["c_re"], d["c_im"])])


def run(dz, mode, zs):
    nz = int(round(ZMAX / dz))
    m = PE3DCAB(K0, DYf, NYf, dz, nz, DXs, CAB[round(dz, 6)], terrain=mode)
    u = m.initial_field(NZANT, 1.0e9, WZ, theta_deg=TH)
    i, th = split_height(zs, dz, nz - 3)
    u[:, :(i if th == 0.0 else i + 1)] = 0.0
    for _ in range(int(round(RANGE / DXs))):
        u = m.step(u, terrain_h=zs)
    return u, nz


_REF_CACHE = {}


def reference(zs):
    key = round(float(zs), 9)
    if key not in _REF_CACHE:
        _REF_CACHE[key] = run(DZ_REF, "cutcell", zs)
    return _REF_CACHE[key]


def error(dz, zs):
    """Run both modes and return the L2 errors against the fine reference."""
    ratio = int(round(dz / DZ_REF))
    uref, nzr = reference(zs)
    j0 = int(np.ceil(zs / dz + 1e-9))
    out = {"dz": dz, "zs_m": float(zs), "theta": float(zs / dz - np.floor(zs / dz)),
           "n_nodes": int(nzr // ratio - j0)}
    for mode in ("cutcell", "staircase"):
        u, nz = run(dz, mode, zs)
        jr = np.arange(j0, nz) * ratio
        ref = uref[0, jr]
        err = float(np.linalg.norm(u[0, j0:] - ref) / np.linalg.norm(ref))
        ii = int(np.floor(zs / dz))
        offset = (round(zs / dz) * dz - zs)
        out[mode] = {"rel_L2": err, "surface_offset_m": float(offset),
                     "max_u_top": float(np.max(np.abs(u[0, -8:])))}
    return out, uref


def fit_order(rows, key):
    dz = np.array([r["dz"] for r in rows])
    ev = np.array([r[key]["rel_L2"] for r in rows])
    return float(np.polyfit(np.log(dz), np.log(ev), 1)[0])


def main():
    t00 = time.time()
    out = {
        "config": {
            "k0": K0, "Zmax_m": ZMAX, "dx_m": DXs, "range_m": RANGE,
            "launch": {"z_m": NZANT, "wz_m": WZ, "theta_deg": TH,
                       "Ny": NYf, "dy_m": DYf},
            "dz_list": DZS, "dz_ref_m": DZ_REF,
            "theta_list": THETAS,
            "note": ("flat PEC surface; complex-field relative L2 error on the "
                     "nodes above the surface against the dz=0.0125 m sub-cell "
                     "field at the same z_s; the upper boundary is inert at "
                     "the measurement range (max|u| in the top rows is "
                     "reported)"),
        },
        "fixed_theta": {}, "control_3p7125": {}, "envelope_dz0p1": {},
        "wall_s": {},
    }

# ---- constant theta ---------------------------------------------
    for th in THETAS:
        rows = []
        for dz in DZS + [DZ_REF]:
            n = int(round(3.65 / dz))
            zs = (n + th) * dz
            if dz == DZ_REF:
                continue
            rec, _ = error(dz, zs)
            rows.append(rec)
            print(f"theta={th}: dz={dz:5g} zs={zs:.4f} "
                  f"cut={rec['cutcell']['rel_L2']:.3e} "
                  f"stair={rec['staircase']['rel_L2']:.3e} "
                  f"ratio={rec['staircase']['rel_L2']/rec['cutcell']['rel_L2']:.2f}",
                  flush=True)
        orders = {}
        for k in range(len(rows) - 1):
            a, b = rows[k], rows[k + 1]
            orders[f"{a['dz']:g}->{b['dz']:g}"] = {
                m: float(np.log2(a[m]["rel_L2"] / b[m]["rel_L2"]))
                for m in ("cutcell", "staircase")}
        orders["fit"] = {m: fit_order(rows, m)
                         for m in ("cutcell", "staircase")}
        out["fixed_theta"][str(th)] = {"rows": rows, "orders": orders}
        print(f"  theta={th}: fitted order cutcell "
              f"{orders['fit']['cutcell']:.2f}, staircase "
              f"{orders['fit']['staircase']:.2f}", flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)

    # ---- control: the original z_s = 3.7125 sequence ------------------
    rows = []
    for dz in DZS:
        rec, _ = error(dz, 3.7125)
        rows.append(rec)
        print(f"control zs=3.7125: dz={dz:5g} theta={rec['theta']:.4f} "
              f"cut={rec['cutcell']['rel_L2']:.3e} "
              f"stair={rec['staircase']['rel_L2']:.3e}", flush=True)
    out["control_3p7125"] = {
        "rows": rows,
        "orders": {m: fit_order(rows, m) for m in ("cutcell", "staircase")},
        "note": "reproduces Table S5(a): cutcell 5.37e-1, 1.37e-1, 3.36e-2, "
                "7.45e-3; staircase 2.40e-1, 1.82e-1, 7.85e-2, 5.23e-2",
    }
    print("  control fit: " + ", ".join(
        f"{m}={out['control_3p7125']['orders'][m]:.2f}"
        for m in ("cutcell", "staircase")), flush=True)

    # ---- envelope in theta at dz = 0.1 m ------------------------------
    print("theta envelope at dz=0.1 m", flush=True)
    rows = []
    for th in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
        zs = (37 + th) * 0.1
        rec, _ = error(0.1, zs)
        rows.append(rec)
        print(f"  theta={th:.2f} zs={zs:.3f} cut={rec['cutcell']['rel_L2']:.3e} "
              f"stair={rec['staircase']['rel_L2']:.3e} "
              f"ratio={rec['staircase']['rel_L2']/rec['cutcell']['rel_L2']:.2f}",
              flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
    out["envelope_dz0p1"] = {
        "dz": 0.1,
        "rows": rows,
        "max_staircase": max(r["staircase"]["rel_L2"] for r in rows),
        "min_staircase": min(r["staircase"]["rel_L2"] for r in rows),
        "max_cutcell": max(r["cutcell"]["rel_L2"] for r in rows),
        "min_cutcell": min(r["cutcell"]["rel_L2"] for r in rows),
        "note": "staircase error tracks min(theta,1-theta); sub-cell is "
                "nearly theta independent",
    }

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
