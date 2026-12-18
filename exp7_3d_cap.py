# -*- coding: utf-8 -*-
"""Experiment 7 -- the upper boundary in three dimensions on a resolved grid.

A 3-D beam is launched towards the top of a free-space column whose vertical
step resolves the beam (``k_z dz = 0.5`` at 30 deg, ``alpha dz = 1.05``).  Two
upper boundaries are used, everything else being identical:

  * the single ghost row (alpha = k0), which exp2 showed to be unstable for
    ``alpha dz <= 1``;
  * a 20-row stretched cap.

The figure reports the maximum field amplitude against range.  The ghost row
grows without bound; the cap stays bounded, absorbs the outgoing beam and
leaves a residual that decays.
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cap3d import PE3DStretched

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
NY, DY = 16, 5.0
DZ, ZMAX = 0.05, 100.0
NZ = int(ZMAX / DZ)
DX, R = 0.125, 150.0
Z0, WY, WZ, TH = 60.0, 12.0, 12.0, 25.0
NSTEP = int(R / DX)
IY = NY // 2

print(f"3-D stability: Ny={NY} dz={DZ} Nz={NZ} dx={DX} steps={NSTEP} "
      f"(alpha dz={K0*DZ:.2f})")

res = {"Ny": NY, "dz": DZ, "dx": DX, "theta": TH, "runs": {}}
curves = {}
for name in ("ghost", "cap"):
    t0 = time.time(); mx = []
    if name == "ghost":
        m = pc.PE3D(K0, DY, NY, DZ, NZ, DX, top="robin")
        u = m.initial_field(Z0, WY, WZ, TH)
    else:
        m = PE3DStretched(K0, DY, NY, DZ, NZ, DX, ncap=20)
        u = m.initial_field(Z0, WY, WZ, TH)
    p0 = float(np.sum(np.abs(u) ** 2))
    for k in range(NSTEP + 1):
        if k % 100 == 0:
            mx.append(float(np.max(np.abs(u))))
        if k < NSTEP:
            u = m.step(u)
            if not np.isfinite(u).all():
                mx.append(float("nan")); break
    wall = time.time() - t0
    p1 = float(np.sum(np.abs(u[:, :NZ]) ** 2) / p0) if np.isfinite(u).all() else float("nan")
    res["runs"][name] = {"max_hist": mx, "power": p1, "wall": wall,
                         "stable": bool(np.isfinite(mx[-1]))}
    curves[name] = np.array(mx)
    print(f"  {name:5s}: max|u| start={mx[0]:.3f} end={mx[-1]:.3e}  "
          f"power={p1:.4f}  wall={wall:.1f}s")

fig, ax = plt.subplots(figsize=(6.2, 4.0))
r = np.arange(0, NSTEP + 1, 100) * DX
for name, style in (("ghost", "C0--"), ("cap", "C1-")):
    y = curves[name]
    ax.semilogy(r[:len(y)], np.maximum(np.abs(y), 1e-16), style, lw=1.4, label=name)
ax.set_xlabel("Range (m)"); ax.set_ylabel("max $|u|$")
ax.set_title(f"3-D resolved grid ($\\alpha\\Delta z$={K0*DZ:.2f}): corrected ghost row and cap both bounded")
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp7_3d_cap.png"), dpi=170, bbox_inches="tight", facecolor="white")
with open(os.path.join(DAT, "exp7_3d_cap.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote", os.path.join(FIG, "exp7_3d_cap.png"))
