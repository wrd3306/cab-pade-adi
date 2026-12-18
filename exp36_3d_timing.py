# -*- coding: utf-8 -*-
"""exp36 -- three-dimensional CPU timing of the CAB sweep for m=2,4,6.

The CAB replaces the tridiagonal z sweep by a banded system with lower
bandwidth m and upper bandwidth 1.  This experiment measures, on the same
3-D grid and the same machine,

  * the full ADI step time per cross-range line, for the ghost row and for
    m=2,4,6 (Ny=16 and Ny=64);
  * the isolated banded LU solve time per line and per Pade pole
    (solve_banded on the same matrices), which is the O(m^2 N) term;
  * the banded storage per line.

The design coefficients are the working ones of cab_design.json (band
5-30 deg, delta=1e-3); alpha=k0 for the ghost row, alpha*dz=1.05.

Output: data/exp36_3d_timing.json and
figures/exp36_3d_timing.png.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab3d import PE3DCAB

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125
DY = 5.0
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
NY = 16
NSTEP = 100
OUT = os.path.join(DAT, "exp36_3d_timing.json")

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C = {r["m"]: np.array([complex(a, b) for a, b in
                       zip(r["c_re"], r["c_im"])]) for r in DES}


def full_step_time(m, Ny, nsteps=NSTEP):
    """Full 3-D march time for CAB m (or ghost when m is None)."""
    if m is None:
        mar = pc.PE3D(K0, DY, Ny, DZ, NZ, DX, top="robin", alpha0=K0)
        u = mar.initial_field(60.0, 12.0, 12.0, 25.0)
    else:
        mar = PE3DCAB(K0, DY, Ny, DZ, NZ, DX, C[m])
        u = mar.initial_field(60.0, 12.0, 12.0, 25.0)
    # warm-up
    for _ in range(2):
        u = mar.step(u)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        u = mar.step(u)
    wall = time.perf_counter() - t0
    return {"Ny": Ny, "nsteps": nsteps, "wall_s": wall,
            "ms_per_step": 1e3 * wall / nsteps,
            "us_per_line_step": 1e6 * wall / (nsteps * Ny)}


def isolated_lu_time(m, Ny, nsteps=NSTEP):
    """Time only the banded LU solve of the z sweep, per line and per pole."""
    if m is None:
        # ghost tridiagonal matrix
        mar = pc.PE3D(K0, DY, Ny, DZ, NZ, DX, top="robin", alpha0=K0)
        cL = mar.cL[0]
        off = cL * mar.Dz
        ab = np.zeros((3, NZ), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        ab[2, -2] = 2.0 * off
        ab[1, -1] = 1.0 - 2.0 * off + 2j * off * DZ * K0
        l, u = 1, 1
        solve = lambda rhs: solve_banded((1, 1), ab, rhs)
    else:
        mar = PE3DCAB(K0, DY, Ny, DZ, NZ, DX, C[m])
        cL = mar.cL[0]
        ab = mar._build_z(cL)
        solve = lambda rhs: solve_banded((m, 1), ab, rhs)
    rhs = (np.sin(np.arange(NZ) * 0.1)
           + 1j * np.cos(np.arange(NZ) * 0.07)).astype(complex)
    # warm-up
    for _ in range(3):
        solve(rhs)
    t0 = time.perf_counter()
    for _ in range(nsteps * Ny):
        solve(rhs)
    wall = time.perf_counter() - t0
    return {"Ny": Ny, "nsteps": nsteps, "wall_s": wall,
            "us_per_solve": 1e6 * wall / (nsteps * Ny),
            "band_bytes": (2 * m + 3) * NZ * 16 if m is not None else 3 * NZ * 16}


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dy": DY, "dz": DZ, "dx": DX,
        "Zmax_m": ZMAX, "Nz": NZ, "nsteps": NSTEP,
        "Ny_values": [16, 64],
        "alpha_rule": "alpha = k0 for the ghost row; alpha_dz = 1.05",
        "note": ("full step: full 3-D PE3D/PE3DCAB march (warm-up discarded); "
                 "isolated: solve_banded on the same z matrices, one pole, "
                 "per cross-range line.  Timings are wall clock on the "
 "machine; compare ratios."),
    }, "full": {}, "isolated": {}, "wall_s": {}}

    for Ny in (16, 64):
        for m in (None, 2, 4, 6):
            key = "ghost" if m is None else f"m{m}"
            r = full_step_time(m, Ny)
            out["full"][f"{key}_Ny{Ny}"] = r
            print(f"  full Ny={Ny} {key:5s}: {r['ms_per_step']:.2f} ms/step, "
                  f"{r['us_per_line_step']:.2f} us/line/step", flush=True)
            r2 = isolated_lu_time(m, Ny)
            out["isolated"][f"{key}_Ny{Ny}"] = r2
            print(f"  LU   Ny={Ny} {key:5s}: {r2['us_per_solve']:.2f} us/solve",
                  flush=True)

    # ratios relative to the ghost row (full step, Ny=16)
    base_full = out["full"]["ghost_Ny16"]["ms_per_step"]
    base_lu = out["isolated"]["ghost_Ny16"]["us_per_solve"]
    for k, v in out["full"].items():
        if k.endswith("Ny16"):
            v["ratio_to_ghost"] = v["ms_per_step"] / base_full
    for k, v in out["isolated"].items():
        if k.endswith("Ny16"):
            v["ratio_to_ghost"] = v["us_per_solve"] / base_lu

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    # ---- figure -----------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.1))
    labels = ["ghost", "m=2", "m=4", "m=6"]
    keys = ["ghost", "m2", "m4", "m6"]
    full = [out["full"][f"{k}_Ny16"]["ms_per_step"] for k in keys]
    lu = [out["isolated"][f"{k}_Ny16"]["us_per_solve"] for k in keys]
    a1.bar(range(4), full, color=["0.5", "C0", "C1", "C2"])
    a1.set_xticks(range(4)); a1.set_xticklabels(labels, fontsize=7)
    a1.set_ylabel("full ADI step (ms, $N_y=16$)")
    a1.set_title("(a) full 3-D step", fontsize=8)
    a1.grid(alpha=0.25, axis="y")
    a2.bar(range(4), lu, color=["0.5", "C0", "C1", "C2"])
    a2.set_xticks(range(4)); a2.set_xticklabels(labels, fontsize=7)
    a2.set_ylabel(r"isolated banded LU ($\mu$s per line)")
    a2.set_title("(b) z-sweep solve, one pole", fontsize=8)
    a2.grid(alpha=0.25, axis="y")
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp36_3d_timing.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
