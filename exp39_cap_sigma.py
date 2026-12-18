# -*- coding: utf-8 -*-
"""exp39 -- stretched-cap trade-off: thickness, attenuation and discrete stretch.

Why a thicker cap is not monotonically better at low elevation
----------------------------------------------------------------
For a cap of Nc rows and one-way attenuation A, the quadratic stretch has
sigma_max = 3A/(Nc dz).  At constant A, thickening the cap reduces sigma_max,
which reduces the reflection from the *discretisation* of the complex stretch;
at constant thickness, raising A increases sigma_max and therefore increases that
discrete reflection.  The two mechanisms compete, and at grazing incidence the
vertical wavelength is comparable to the cap thickness, so the low-angle
reflection is a coherent sum of distributed reflections whose phase depends on
the thickness rather than a monotone function of the total attenuation.

This experiment measures both cuts on the same 10 m-waist beam as exp9:
  (a) Nc = 20, 40, 80, 160, 240 at A = 12 nepers (thickness scan);
  (b) Nc = 40 at A = 6, 12, 24, 48 nepers (attenuation / sigma scan),
at 5 and 15 deg.  The residual power is measured in the physical columns only
(rows 0..Nz-1), as in exp9.

Output: data/exp39_cap_sigma.json and
figures/exp39_cap_tradeoff.png.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
DZ = 0.05
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ
Z0 = 50.0
WAIST = 10.0
OUT = os.path.join(DAT, "exp39_cap_sigma.json")


def nsteps_for(theta):
    x_end = (ZMAX + 4.0 * WAIST - Z0) / np.tan(np.deg2rad(theta))
    return int(round(x_end / DX))


def run(ncap, atten, theta):
    nst = nsteps_for(theta)
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((Z - Z0) / WAIST) ** 2) * np.exp(1j * kz * Z)
    u = np.concatenate([u.astype(complex), np.zeros(ncap, dtype=complex)])
    p0 = float(np.sum(np.abs(u[:NZ]) ** 2))
    mar = PE2DStretched(K0, DZ, NZ, DX, ncap=ncap, atten_neper=atten)
    t0 = time.time()
    u = mar.run(u, nst, store=False)
    wall = time.time() - t0
    p_res = float(np.sum(np.abs(u[:NZ]) ** 2) / p0)
    return {"ncap": ncap, "atten_neper": atten, "theta": theta,
            "nsteps": nst, "power_res": p_res,
            "R_meas": float(np.sqrt(max(p_res, 0.0))), "wall_s": wall,
            "sigma_max_per_m": 3.0 * atten / (ncap * DZ),
            "sigma_at_top_per_m": 3.0 * atten / (ncap * DZ)}


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX,
        "Nz": NZ, "z0_m": Z0, "waist_m": WAIST, "angles_deg": [5, 15],
        "note": ("residual power is summed over the physical rows 0..Nz-1 "
                 "only; cap rows are excluded, as in exp9.  sigma_max = "
                 "3 A/(Nc dz) is the maximum of the quadratic stretch."),
    }, "thickness_scan": {}, "attenuation_scan": {}, "wall_s": {}}

    for th in (5, 15):
        rows = {}
        for nc in (20, 40, 80, 160, 240):
            r = run(nc, 12.0, th)
            rows[str(nc)] = r
            print(f"  theta={th:2d} Nc={nc:3d} A=12: R={r['R_meas']:.3e} "
                  f"sigma_max={r['sigma_max_per_m']:.2f}/m", flush=True)
        out["thickness_scan"][str(th)] = rows

    for th in (5, 15):
        rows = {}
        for A in (6.0, 12.0, 24.0, 48.0):
            r = run(40, A, th)
            rows[str(A)] = r
            print(f"  theta={th:2d} Nc=40 A={A:4.1f}: R={r['R_meas']:.3e} "
                  f"sigma_max={r['sigma_max_per_m']:.2f}/m", flush=True)
        out["attenuation_scan"][str(th)] = rows

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    for th, col in ((5, "C1"), (15, "C0")):
        rows = out["thickness_scan"][str(th)]
        ncs = sorted(int(k) for k in rows)
        a1.semilogy(ncs, [rows[str(n)]["R_meas"] for n in ncs], "o-",
                    color=col, ms=4, label=f"{th}$^\\circ$")
    a1.set_xlabel("cap rows $N_c$ (at 12 nepers)")
    a1.set_ylabel("measured reflection $R$")
    a1.set_title("(a) thickness at fixed attenuation", fontsize=8)
    a1.grid(alpha=0.25, which="both"); a1.legend(fontsize=6.5)
    for th, col in ((5, "C1"), (15, "C0")):
        rows = out["attenuation_scan"][str(th)]
        As = sorted(float(k) for k in rows)
        a2.semilogy(As, [rows[str(A)]["R_meas"] for A in As], "o-",
                    color=col, ms=4, label=f"{th}$^\\circ$")
    a2.set_xlabel("one-way attenuation $A$ (neper, 40 rows)")
    a2.set_ylabel("measured reflection $R$")
    a2.set_title("(b) attenuation at fixed thickness", fontsize=8)
    a2.grid(alpha=0.25, which="both"); a2.legend(fontsize=6.5)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp39_cap_tradeoff.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
