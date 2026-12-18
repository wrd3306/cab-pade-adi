# -*- coding: utf-8 -*-
"""exp29 -- 2 x 2 control of the first-order row on the terrain grid.

The first-order row diverged over both the flat and the oblique-ridge surface
at alpha*dz = 2.09 when the coupling A[N-2,N-1] was zeroed.  The divergence was
traced to the banded storage of the row (Section II-C of the paper,
exp31_ghost_assembly.py).  With that entry retained the row is stable, and this
experiment repeats the control.

2 x 2 control on the production terrain grid (Ny = 48, dy = 5 m, dz = 0.1 m,
Zmax = 400 m, dx = 5 m, 12 km, sub-cell Dirichlet surface, the launch of
Section VI-G):

        {flat surface, oblique ridge} x {ghost row, CAB m = 4}.

All four cells are expected to be bounded with the canonical assembly.  The
ghost row is then repeated on the ridge and on the flat surface at dz = 0.05 m
and dz = 0.2 m; alpha*dz = 1.05, 2.09 and 4.19 at the three steps.

Diagnostics per step: running max amplitude, the amplitude of the top row, the
ghost-to-top ratio |psi_{N+1}/psi_N| and the power in the top 5 % of the
column, recorded at a coarse range interval.

Output: ``data/exp29_ghost_terrain_control.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab3d import PE3DCAB

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp29_ghost_terrain_control.json")

K0 = 2 * np.pi * 1e9 / 3e8
NY, DY = 48, 5.0
DX = 5.0
RMAX = 12000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ, THETA = 30.0, 40.0, 25.0, 1.2
H0, X0, LX, LY = 150.0, 6000.0, 1000.0, 200.0
S_OBL = np.tan(np.deg2rad(25.0))
ZMAX = 400.0
REC = 100
AMP_OK = 1e3

Y = (np.arange(NY) - NY // 2) * DY

DES = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]


def cab_for(dz):
    r = next(r for r in DES if r["m"] == 4 and abs(r["dz"] - dz) < 1e-9)
    return np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])]), r


def terrain_h(x):
    d = x - X0 - S_OBL * Y
    return H0 * np.exp(-(d / LX) ** 2 - (Y / LY) ** 2)


out = {"config": {
    "f_Hz": 1e9, "k0": K0, "Ny": NY, "dy_m": DY, "dx_m": DX, "range_m": RMAX,
    "nsteps": NSTEP, "Zmax_m": ZMAX,
    "z_antenna_m": Z_ANT, "waist_y_m": WY, "waist_z_m": WZ,
    "elevation_deg": THETA,
    "terrain": {"h0_m": H0, "x0_m": X0, "Lx_m": LX, "Ly_m": LY,
                "oblique_deg": 25.0},
    "alpha_rule": "alpha = k0 for the ghost row",
    "record_interval_m": REC * DX,
    "cells": "flat/ridge x ghost/CAB at dz = 0.1 m, then ridge and flat "
             "with the ghost row at dz = 0.05 and 0.2 m"},
    "note": ("canonical assembly (A[N-2,N-1] retained); alpha*dz = 1.05, "
             "2.09, 4.19 at dz = 0.05, 0.1, 0.2 m.  All four cells of the "
             "2 x 2 control and both dz scans are bounded; the zeroed-coupling storage diverged "
             "at alpha*dz = 2.09")}


def top_row_diagnostics(mm, u, dz):
    """Top-row amplitude and ghost ratio, plus energy in the top 5 % band."""
    nz = u.shape[1]
    top = float(np.max(np.abs(u[:, -1])))
    if isinstance(mm, PE3DCAB):
        s = -mm.c[0] * u[:, -1]
        for j in range(2, mm.m + 1):
            s -= mm.c[j - 1] * u[:, nz - j]
        ghost = s
    else:
        a = K0
        ghost = u[:, -2] + 2.0 * dz * 1j * a * u[:, -1]
    den = np.abs(u[:, -1]) + 1e-300
    ratio = np.abs(ghost) / den
    ntop = max(2, int(round(0.05 * nz)))
    ptop = float(np.sum(np.abs(u[:, -ntop:]) ** 2)
                 / (np.sum(np.abs(u) ** 2) + 1e-300))
    return top, float(np.max(ratio)), float(np.median(ratio)), ptop


def run_case(tag, dz, ridge, boundary):
    nz = int(round(ZMAX / dz))
    cab, rec = cab_for(dz)
    if boundary == "ghost":
        mm = pc.PE3D(K0, DY, NY, dz, nz, DX, top="robin",
                     alpha0=K0, terrain="cutcell")
    else:
        mm = PE3DCAB(K0, DY, NY, dz, nz, DX, cab, terrain="cutcell")
    u = mm.initial_field(Z_ANT, WY, WZ, theta_deg=THETA)
    p0 = float(np.sum(np.abs(u) ** 2))
    amp, top, ratio, ptop, rec_x = [], [], [], [], []
    finite = True
    t0 = time.time()
    for k in range(NSTEP):
        h = terrain_h((k + 1) * DX) if ridge else 0.0
        u = mm.step(u, terrain_h=h)
        if not np.isfinite(u).all():
            finite = False
            break
        if (k + 1) % REC == 0:
            rr = top_row_diagnostics(mm, u, dz)
            amp.append(float(np.max(np.abs(u))))
            top.append(rr[0])
            ratio.append(rr[1])
            ptop.append(rr[3])
            rec_x.append((k + 1) * DX)
    wall = time.time() - t0
    amax = float(np.max(amp)) if amp else float("inf")
    r = {"dz_m": dz, "alpha_dz": float(K0 * dz), "surface": ("ridge" if ridge
                                                            else "flat"),
         "boundary": boundary, "Nz": nz, "wall_s": wall,
         "cab_maxR_dB": (None if boundary == "ghost"
                         else float(rec["maxR_dB"])),
         "stable": bool(finite and amax < AMP_OK),
         "max_abs_run": amax,
         "max_abs_final": float(np.max(np.abs(u))) if finite else float("nan"),
         "power_ratio": (float(np.sum(np.abs(u) ** 2) / p0) if finite
                         else float("nan")),
         "launch_power": p0,
         "record_x_m": rec_x, "max_abs_hist": amp, "top_row_hist": top,
         "ghost_ratio_hist": ratio, "top5_power_frac_hist": ptop}
    out["runs"][tag] = r
    print(f"  {tag:16s} ({boundary:5s} {r['surface']:5s} dz={dz:4.2f}): "
          f"alpha*dz={K0*dz:5.2f} max|u|={amax:.3e} "
          f"stable={r['stable']} ({wall:.0f}s)", flush=True)
    return r


def main():
    t00 = time.time()
    out["runs"] = {}
    out["wall_s"] = {}

    # ---------------- the 2 x 2 control at dz = 0.1 m -------------------
    print("== 2 x 2 control: {flat, ridge} x {ghost, CAB} at dz = 0.1 m ==",
          flush=True)
    for boundary in ("ghost", "cab"):
        for ridge in (False, True):
            tag = f"{'ridge' if ridge else 'flat'}_{boundary}"
            run_case(tag, 0.1, ridge, boundary)
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)

    # ---------------- dz scan with the ghost row ------------------------
    print("\n== ghost row vs vertical step: ridge and flat ==", flush=True)
    for dz in (0.05, 0.2):
        for ridge in (True, False):
            tag = f"{'ridge' if ridge else 'flat'}_ghost_dz{str(dz).replace('.','p')}"
            run_case(tag, dz, ridge, "ghost")
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)

    # ---------------- control summary -----------------------------------
    print("\n== control summary ==", flush=True)
    summ = {}
    for boundary in ("ghost", "cab"):
        for surface in ("flat", "ridge"):
            tag = f"{surface}_{boundary}"
            r = out["runs"][tag]
            summ[tag] = {"stable": r["stable"], "max_abs_run": r["max_abs_run"],
                         "max_abs_final": r["max_abs_final"],
                         "dz_m": r["dz_m"], "alpha_dz": r["alpha_dz"]}
    out["control_summary"] = summ
    out["conclusion"] = {
        "flat_ghost_stable": summ["flat_ghost"]["stable"],
        "ridge_ghost_stable": summ["ridge_ghost"]["stable"],
        "flat_cab_stable": summ["flat_cab"]["stable"],
        "ridge_cab_stable": summ["ridge_cab"]["stable"],
        "terrain_required_for_divergence": bool(
            summ["flat_ghost"]["stable"] and not summ["ridge_ghost"]["stable"]),
    }
    print(json.dumps(out["conclusion"], indent=1), flush=True)

    # ghost ratio at the last recorded range in the diverging case
    for tag, r in out["runs"].items():
        if r["ghost_ratio_hist"]:
            out["runs"][tag]["ghost_ratio_last"] = r["ghost_ratio_hist"][-1]
            out["runs"][tag]["ghost_ratio_max"] = float(
                np.max(r["ghost_ratio_hist"]))
            out["runs"][tag]["n_records"] = len(r["ghost_ratio_hist"])

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
