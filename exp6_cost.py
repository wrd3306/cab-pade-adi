# -*- coding: utf-8 -*-
"""Experiment 6 -- cost of the boundary options.

The z sweep solves one tridiagonal system of size ``Nz`` per cross-range line
and per pole, so both memory and time scale with ``Nz``.  A boundary that adds
rows therefore costs a constant fraction of the sweep, independent of ``Ny``.

Measured on the same physical column (Zmax = 400 m, dz = 0.05 m, 8000 rows)
with 200 range steps; ``Ny`` is the number of cross-range lines that a 3-D run
would solve at once (64 here).
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
ZMAX = 400.0
NZ = int(ZMAX / DZ)
DX = 0.125
NSTEP = 200
NY = 64

m = pc.PE2D(K0, DZ, NZ, DX, top="robin")
u0 = m.initial_field(np.arange(NZ) * DZ, 80.0, 15.0)
t0 = time.time()
u = u0.copy()
for _ in range(NSTEP):
    u = m.step(u)
t_ghost = time.time() - t0

rows = [("ghost row (alpha=k0)", NZ), ("20-row stretched cap", NZ + 20),
        ("160-row stretched cap", NZ + 160)]
res = {"dz": DZ, "Nz_phys": NZ, "steps": NSTEP, "t_ghost": t_ghost, "Ny": NY, "rows": {}}
print(f"physical column {NZ} rows, {NSTEP} steps, ghost {t_ghost:.2f}s")
for name, nz in rows:
    dof2 = nz
    dof3 = nz * NY
    rel = nz / NZ
    res["rows"][name] = {"Nz": nz, "dof_2d": dof2, "dof_3d": dof3, "rel": rel,
                         "time_est": t_ghost * rel}
    print(f"  {name:24s} Nz={nz:6d}  DOF(3D,Ny=64)={dof3:8d}  "
          f"relative cost={rel:5.3f}  time~{t_ghost*rel:.2f}s")

# measured time for one cap run
for ncap in (20, 160):
    mc = PE2DStretched(K0, DZ, NZ, DX, ncap=ncap)
    u = mc.initial_field(np.arange(NZ) * DZ, 80.0, 15.0)
    t0 = time.time()
    for _ in range(NSTEP):
        u = mc.step(u)
    wall = time.time() - t0
    res["rows"][f"{ncap}-row stretched cap"]["time_measured"] = wall
    print(f"  measured {ncap}-row cap: {wall:.2f}s  (ghost {t_ghost:.2f}s, "
          f"ratio {wall/t_ghost:.3f})")

with open(os.path.join(DAT, "exp6_cost.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote", os.path.join(DAT, "exp6_cost.json"))
