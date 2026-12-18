# -*- coding: utf-8 -*-
"""exp25 -- cross-range (Ny) convergence of the three-dimensional terrain case.

The 3-D study uses one cross-range resolution (Ny = 16/32/48).  The lee-window
error (0.28 dB) is the number most in need of a y-convergence check, because it
is produced by laterally scattered terrain flux.

This experiment repeats the production 3-D oblique-ridge case of exp20 on
Ny = 16, 32, 64 with the physical cross-range width held constant (240 m, so
dy = 15, 7.5, 3.75 m).  For each Ny it runs the tall-domain reference
(Zmax = 800 m, 200-row cap) and the m = 4 CAB at Zmax = 400 m, both with the
sub-cell Dirichlet surface, and evaluates the core / lee / full-height RMS.
It also compares the 12 km loss profiles of consecutive Ny to separate the
change of the *solution* from the change of the *boundary metric*.

Output: ``data/exp25_ny_convergence.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab3d import PE3DCAB
from pecore.cap3d import PE3DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp25_ny_convergence.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ, ZMAX = 0.1, 400.0
NZ = int(round(ZMAX / DZ))
ZMAX_TALL = 800.0
NZ_TALL = int(round(ZMAX_TALL / DZ))
DX = 5.0
RMAX = 12000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ, THETA = 30.0, 40.0, 25.0, 1.2
H0, X0, LX, LY = 150.0, 6000.0, 1000.0, 200.0
OBL = np.tan(np.deg2rad(25.0))
NCAP = 20
WIDTH = 240.0                       # physical cross-range width, constant
NY_LIST = (16, 32, 64)
REC = 200

DES = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]
R4 = next(r for r in DES if r["m"] == 4 and abs(r["dz"] - DZ) < 1e-12)
CAB4 = np.array([complex(a, b) for a, b in zip(R4["c_re"], R4["c_im"])])

out = {"config": {"f_Hz": 1e9, "k0": K0, "dz": DZ, "Zmax": ZMAX,
                  "Nz": NZ, "dx": DX, "range_m": RMAX, "nsteps": NSTEP,
                  "z_antenna_m": Z_ANT, "waist_y_m": WY, "waist_z_m": WZ,
                  "elevation_deg": THETA, "cross_range_width_m": WIDTH,
                  "Ny_list": list(NY_LIST),
                  "terrain": {"h0_m": H0, "x0_m": X0, "Lx_m": LX,
                              "Ly_m": LY, "oblique_deg": 25.0},
                  "cab_m": 4, "cab_maxR_dB": float(R4["maxR_dB"]),
                  "cap_rows": NCAP, "tall_Zmax_m": ZMAX_TALL,
                  "tall_cap_rows": 200,
                  "method": "sub-cell (cut-cell) Dirichlet surface"},
       "runs": {}, "metrics": {}, "cross_Ny": {}, "wall_s": {}}


def make_terrain(x, Y):
    d = x - X0 - OBL * Y
    return H0 * np.exp(-(d / LX) ** 2 - (Y / LY) ** 2)


def power_profile(u, zmax=ZMAX):
    nz = int(round(zmax / DZ))
    return np.mean(np.abs(u[:, :nz]) ** 2, axis=0)


def run_case(Ny, boundary, zmax=ZMAX, ncap=NCAP):
    dy = WIDTH / Ny
    Y = (np.arange(Ny) - Ny // 2) * dy
    nz = int(round(zmax / DZ))
    Z = np.arange(nz) * DZ
    terrain = lambda x: make_terrain(x, Y)
    if boundary == "ghost":
        m = pc.PE3D(K0, dy, Ny, DZ, nz, DX, top="robin", terrain="cutcell")
    elif boundary == "cab":
        m = PE3DCAB(K0, dy, Ny, DZ, nz, DX, CAB4, terrain="cutcell")
    else:
        m = PE3DStretched(K0, dy, Ny, DZ, nz, DX, ncap=ncap, terrain="cutcell")
    u0 = m.initial_field(Z_ANT, WY, WZ, theta_deg=THETA)
    P0 = float(np.sum(np.abs(u0) ** 2))
    u = u0.copy()
    if u.shape[1] < m.Nz:              # cap3d.initial_field already pads
        u = np.concatenate([u, np.zeros((Ny, m.Nz - nz), dtype=complex)],
                           axis=1)
    t0 = time.time()
    hist = [float(np.max(np.abs(u[:, :nz])))]
    for k in range(NSTEP):
        u = m.step(u, terrain_h=terrain((k + 1) * DX))
        if (k + 1) % REC == 0:
            hist.append(float(np.max(np.abs(u[:, :nz]))))
    wall = time.time() - t0
    prof = power_profile(u)
    rec = {"Ny": Ny, "dy": dy, "boundary": boundary,
           "Zmax_m": float(zmax), "ncap": int(ncap if boundary == "cap" else 0),
           "wall_s": wall, "power_ratio_0_400": float(
               np.sum(np.abs(u[:, :NZ]) ** 2) / P0),
           "max_abs_u_run": float(np.max(hist)),
           "max_abs_u_final": float(np.max(np.abs(u[:, :NZ]))),
           "stable": bool(np.isfinite(hist[-1]) and hist[-1] < 1e3),
           "power_z": prof.tolist()}
    print(f"  Ny={Ny:2d} {boundary:5s} Zmax={zmax:.0f}: power="
          f"{rec['power_ratio_0_400']:.4f} max|u|={rec['max_abs_u_run']:.3f} "
          f"({wall:.0f}s)", flush=True)
    return rec


def main():
    t00 = time.time()
    Z = np.arange(NZ) * DZ
    for Ny in NY_LIST:
        print(f"== Ny = {Ny} (dy = {WIDTH/Ny:.2f} m) ==", flush=True)
        out["runs"][str(Ny)] = {
            "tall": run_case(Ny, "cap", zmax=ZMAX_TALL, ncap=200),
            "cab": run_case(Ny, "cab")}
        out["wall_s"][str(Ny)] = sum(
            v["wall_s"] for v in out["runs"][str(Ny)].values())
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)

    # ---- boundary metrics against the tall run at the same Ny -----------
    print("== boundary metrics vs the tall run at the same Ny ==", flush=True)
    for Ny in NY_LIST:
        runs = out["runs"][str(Ny)]
        pref = np.asarray(runs["tall"]["power_z"])
        db_ref = 10 * np.log10(pref / pref.max() + 1e-30)
        core = db_ref > -20.0
        lee = (Z < H0) & (db_ref > -50.0) & (db_ref <= -5.0)
        full = db_ref > -40.0
        row = {"masks": {k: int(v.sum()) for k, v in
                         (("core", core), ("lee", lee), ("full", full))}}
        for tag in ("cab",):
            p = np.asarray(runs[tag]["power_z"])
            db = 10 * np.log10(p / pref.max() + 1e-30)
            for kname, mask in (("core", core), ("lee", lee), ("full", full)):
                row[f"rms_{kname}_dB"] = float(np.sqrt(
                    np.mean((db[mask] - db_ref[mask]) ** 2)))
        out["metrics"][str(Ny)] = row
        print(f"  Ny={Ny:2d}: core={row['rms_core_dB']:.3f} "
              f"lee={row['rms_lee_dB']:.3f} full={row['rms_full_dB']:.3f} dB",
              flush=True)

    # ---- change of the solution itself across Ny ------------------------
    print("== profile change across Ny (against Ny = 64) ==", flush=True)
    ref = np.asarray(out["runs"]["64"]["tall"]["power_z"])
    db64 = 10 * np.log10(ref / ref.max() + 1e-30)
    mask = db64 > -40.0
    for Ny in (16, 32):
        p = np.asarray(out["runs"][str(Ny)]["tall"]["power_z"])
        db = 10 * np.log10(p / p.max() + 1e-30)
        out["cross_Ny"][str(Ny)] = {
            "rms_profile_vs_Ny64_dB": float(np.sqrt(
                np.mean((db[mask] - db64[mask]) ** 2))),
            "n_points": int(mask.sum())}
        print(f"  Ny={Ny:2d} tall profile vs Ny=64: "
              f"{out['cross_Ny'][str(Ny)]['rms_profile_vs_Ny64_dB']:.3f} dB",
              flush=True)
    # boundary metric change beyond Ny = 32
    m32 = out["metrics"]["32"]
    m64 = out["metrics"]["64"]
    out["change_32_to_64_dB"] = {
        k: float(abs(m64[f"rms_{k}_dB"] - m32[f"rms_{k}_dB"]))
        for k in ("core", "lee", "full")}
    print("  metric change Ny=32 -> 64: "
          + ", ".join(f"{k}={v:.4f} dB"
                      for k, v in out["change_32_to_64_dB"].items()))

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
