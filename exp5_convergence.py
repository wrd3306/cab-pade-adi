# -*- coding: utf-8 -*-
"""Experiment 5 -- discretisation convergence with the Strang-symmetric split step.

Free space, on-axis, PEC ground.  A fine run on the same grid family is the
reference (the split-step Fourier solution is exact in z, so the error measured
here is the finite-difference discretisation of the *marcher*, not of the
reference).

Two scans:
  * ``dx`` with ``dz`` constant  -> range-step order
  * ``dz`` with ``dx`` constant  -> vertical order
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cap import PE2DStretched

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
ZMAX = 400.0
Z_ANT = 80.0
WAIST = 15.0
R = 2000.0


def field_onaxis(dz, dx, nz=None):
    nz = int(round(ZMAX / dz)) if nz is None else int(nz)
    z = np.arange(nz) * dz
    m = PE2DStretched(K0, dz, nz, dx, ncap=20)
    u0 = m.initial_field(z, Z_ANT, WAIST)
    peak = float(np.max(np.abs(u0)))
    u = m.run(u0, int(R / dx))
    return z, pc.to_db(u, peak), peak


print(f"convergence: free space, R={R} m, z_ant={Z_ANT} m, waist={WAIST} m")

# ---- dx scan -----------------------------------------------------------
dz_fix = 0.1
ref_x, ref_dx, _ = field_onaxis(dz_fix, 0.02)
dxs = [2.0, 1.0, 0.5, 0.25]
err_x = []
for dx in dxs:
    z, d, _ = field_onaxis(dz_fix, dx)
    msk = (ref_dx > -30)
    err_x.append(float(np.sqrt(np.mean((d[msk] - ref_dx[msk]) ** 2))))
print("  dx scan:", [f"{dx}: {e:.2e}" for dx, e in zip(dxs, err_x)])
p_x = float(np.polyfit(np.log(dxs), np.log(err_x), 1)[0])
print(f"  order p_dx = {p_x:.2f}")

# ---- dz scan -----------------------------------------------------------
dx_fix = 0.125
dzs = [0.4, 0.2, 0.1]
z_ref, d_ref, _ = field_onaxis(0.05, dx_fix)
err_z = []
for dz in dzs:
    z, d, _ = field_onaxis(dz, dx_fix)
    ref_on_z = np.interp(z, z_ref, d_ref)
    msk = (ref_on_z > -30)
    msk[:5] = False
    err_z.append(float(np.sqrt(np.mean((d[msk] - ref_on_z[msk]) ** 2))))
print("  dz scan:", [f"{dz}: {e:.2e}" for dz, e in zip(dzs, err_z)])
p_z = float(np.polyfit(np.log(dzs), np.log(err_z), 1)[0])
print(f"  order p_dz = {p_z:.2f}")

fig, ax = plt.subplots(figsize=(6.0, 4.2))
ax.loglog(dxs, err_x, "o-", label=f"$\\Delta x$ scan (p={p_x:.2f})")
ax.loglog(dzs, err_z, "s-", label=f"$\\Delta z$ scan (p={p_z:.2f})")
ax.set_xlabel("step (m)"); ax.set_ylabel("RMS vs reference (dB)")
ax.grid(True, which="both", alpha=0.3); ax.legend()
ax.set_title("Convergence with the corrected refraction split step")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp5_convergence.png"), dpi=170, bbox_inches="tight", facecolor="white")
with open(os.path.join(DAT, "exp5_convergence.json"), "w") as f:
    json.dump({"dx": dxs, "err_dx": err_x, "p_dx": p_x,
               "dz": dzs, "err_dz": err_z, "p_dz": p_z}, f, indent=1)
print("wrote", os.path.join(FIG, "exp5_convergence.png"))
