# -*- coding: utf-8 -*-
"""Experiment 14 -- the compact absorbing boundary in the 3-D ADI marcher.

Four angles for the reflection sweep, one history run for the figure, and a
4 000-step (500 m) boundary-noise stability run.  The JSON is written after
every stage so that a partial result is never lost.

Grid of exp7: Ny = 16, dy = 5 m, dz = 0.05 m (alpha dz = 1.05), dx = 0.125 m."""
import os
import sys
import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import relation_reflection
from pecore.cab3d import PE3DCAB

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp14_3d_cab.json")

K0 = 2 * np.pi * 1e9 / 3e8
NY, DY = 16, 5.0
DZ, ZMAX = 0.05, 100.0
NZ = int(round(ZMAX / DZ))
DX = 0.125
Z0, WY, WZ, TH = 60.0, 12.0, 12.0, 25.0
NSTEP = int(150.0 / DX)

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
R4 = next(r for r in DES if r["m"] == 4)
R6 = next(r for r in DES if r["m"] == 6)
CAB4 = np.array([complex(a, b) for a, b in zip(R4["c_re"], R4["c_im"])])
CAB6 = np.array([complex(a, b) for a, b in zip(R6["c_re"], R6["c_im"])])

out = {"config": {"Ny": NY, "dy": DY, "dz": DZ, "Nz": NZ, "dx": DX,
                  "Zmax": ZMAX, "z0": Z0, "wy": WY, "wz": WZ,
                  "alpha_dz": K0 * DZ}, "sweep": [], "stability": {}}


def dump():
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


print(f"3-D CAB: Ny={NY} dz={DZ} Nz={NZ} dx={DX} alpha dz={K0*DZ:.2f}",
      flush=True)


def maxhist(c, theta=TH, nstep=NSTEP, rec=100):
    m = PE3DCAB(K0, DY, NY, DZ, NZ, DX, c)
    u = m.initial_field(Z0, WY, WZ, theta)
    mx = [float(np.max(np.abs(u)))]
    for k in range(1, nstep + 1):
        u = m.step(u)
        if k % rec == 0:
            mx.append(float(np.max(np.abs(u))))
    return mx


def measure(theta, c, waist=10.0):
    nst = int(np.ceil(((ZMAX + 4.0 * waist - Z0) / np.tan(np.deg2rad(theta))) / DX))
    m = PE3DCAB(K0, DY, NY, DZ, NZ, DX, c)
    u = m.initial_field(Z0, WY, WZ, theta)
    p0 = float(np.sum(np.abs(u) ** 2))
    for _ in range(nst):
        u = m.step(u)
    p_res = float(np.sum(np.abs(u) ** 2) / p0)
    return {"theta": theta, "nsteps": nst, "R_meas": float(np.sqrt(p_res)),
            "power_res": p_res, "maxamp": float(np.max(np.abs(u)))}


def predict_R(c, theta, waist=10.0, npts=20001):
    kz0 = K0 * np.sin(np.deg2rad(theta))
    kz = np.linspace(kz0 - 5.0 / waist, kz0 + 5.0 / waist, npts)
    th = np.arcsin(np.clip(kz / K0, -1.0, 1.0))
    R = relation_reflection(c, K0 * np.sin(th) * DZ)
    w = np.exp(-(kz - kz0) ** 2 * waist ** 2 / 2.0)
    return float(np.sqrt(np.sum(R ** 2 * w) / np.sum(w)))


# ------------------------------------------------------------------ history
t0 = time.time()
out["cab4_max_hist"] = maxhist(CAB4)
print(f"  CAB4 25 deg, 150 m: max|u| {out['cab4_max_hist'][0]:.2e} -> "
      f"{out['cab4_max_hist'][-1]:.2e}  ({time.time()-t0:.0f}s)", flush=True)
dump()

# ------------------------------------------------------------------ sweep
for th in (15.0, 20.0, 25.0, 30.0):
    t0 = time.time()
    r = measure(th, CAB4)
    r["R_rel"] = float(R4["R_at_deg"][f"{th:.0f}"])
    r["R_pred"] = predict_R(CAB4, th)
    out["sweep"].append(r)
    dump()
    print(f"  theta={th:4.0f}: {r['nsteps']:5d} steps  R_meas={r['R_meas']:.3e}"
          f"  R_pred={r['R_pred']:.3e}  ratio={r['R_meas']/r['R_pred']:.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

r = measure(25.0, CAB6)
r["R_rel"] = float(R6["R_at_deg"]["25"])
r["R_pred"] = predict_R(CAB6, 25.0)
r["m"] = 6
out["cab6_25deg"] = r
dump()
print(f"  CAB6 theta=25: R_meas={r['R_meas']:.3e} R_pred={r['R_pred']:.3e}",
      flush=True)

# ------------------------------------------------------------------ stability
t0 = time.time()
rng = np.random.default_rng(7)
z = np.arange(NZ) * DZ
y = (np.arange(NY) - NY // 2) * DY
Yg, Zg = np.meshgrid(y, z, indexing="ij")
noise = (rng.standard_normal((NY, NZ)) + 1j * rng.standard_normal((NY, NZ)))
u = 1e-3 * noise * np.exp(-((Zg - (ZMAX - 10.0)) / 10.0) ** 2)
u[:, 0] = 0.0
m = PE3DCAB(K0, DY, NY, DZ, NZ, DX, CAB4)
nst = 4000
mx = []
for k in range(nst + 1):
    if k % 500 == 0:
        mx.append(float(np.max(np.abs(u))))
    if k < nst:
        u = m.step(u)
mxarr = np.asarray(mx)
rate = float(np.mean(np.diff(np.log(np.maximum(mxarr[-4:], 1e-300)))) / 500.0)
out["stability"] = {"nsteps": nst, "range_m": nst * DX, "max_hist": mx,
                    "hist_every": 500, "tail_growth_per_step": rate,
                    "stable": bool(mxarr[-1] < 100.0)}
dump()
print(f"  stability {nst} steps: max|u| {mxarr[0]:.2e} -> {mxarr[-1]:.2e}"
      f"  tail rate/step={rate:.2e}  ({time.time()-t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ figure
e7 = json.load(open(os.path.join(DAT, "exp7_3d_cap.json")))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))
rr = np.arange(0, NSTEP + 1, 100) * DX
ax1.semilogy(rr[:len(e7["runs"]["ghost"]["max_hist"])],
             np.maximum(e7["runs"]["ghost"]["max_hist"], 1e-16), "C0--", lw=1.3,
             label="ghost row ($\\alpha=k_0$)")
ax1.semilogy(rr[:len(e7["runs"]["cap"]["max_hist"])],
             np.maximum(e7["runs"]["cap"]["max_hist"], 1e-16), "C1-", lw=1.3,
             label="20-row cap")
mx4 = np.asarray(out["cab4_max_hist"])
ax1.semilogy(rr[:len(mx4)], np.maximum(mx4, 1e-16), "C2-.", lw=1.5,
             label="CAB, $m=4$")
ax1.set_xlabel("Range (m)")
ax1.set_ylabel("max $|u|$")
ax1.set_title("(a) 3-D resolved grid, 25$^\\circ$ beam")
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(fontsize=8)

th = [s["theta"] for s in out["sweep"]]
ax2.semilogy(th, [s["R_pred"] for s in out["sweep"]], "k-", lw=1.4,
             label="design (spectrum average)")
ax2.semilogy(th, [s["R_meas"] for s in out["sweep"]], "o", ms=7,
             label="measured, 3-D march")
ax2.set_xlabel("Elevation angle $\\theta$ (deg)")
ax2.set_ylabel("Reflection coefficient $|R|$")
ax2.set_title("(b) Measured versus design")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp14_3d_cab.png"), dpi=170,
            bbox_inches="tight", facecolor="white")
print("wrote exp14_3d_cab.json and exp14_3d_cab.png", flush=True)
