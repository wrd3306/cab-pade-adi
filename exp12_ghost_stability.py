# -*- coding: utf-8 -*-
"""exp12 -- stability of the first-order row versus the vertical step.

A 30 deg plane wave is marched 100 steps without renormalisation on a grid
whose vertical step is varied; alpha = k0.  Both assemblies are recorded:

* the canonical assembly, which keeps A[N-2,N-1] = off;
* the zeroed-coupling storage, which sets that entry to zero
  (the ``legacy_ghost`` option of the marcher);
* the m = 4 compact row on the same grid, for reference.

The canonical row returns O(1) at every step; the zeroed-coupling storage grows
on the grids where the missing coupling decouples the top row.

Output: ``data/exp12_ghost_stability.json``."""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
ZMAX = 300.0
DZS = [0.02, 0.03, 0.04, 0.05, 0.08, 0.10, 0.25]
NSTEP = 100
THETA = 30.0

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = np.array([complex(a, b) for a, b in
                 zip(next(r for r in DES if r["m"] == 4)["c_re"],
                     next(r for r in DES if r["m"] == 4)["c_im"])])

kz = K0 * np.sin(np.deg2rad(THETA))
rows = []
for dz in DZS:
    Nz = int(round(ZMAX / dz))
    Z = np.arange(Nz) * dz
    u0 = np.exp(1j * kz * Z).astype(complex)
    u0[0] = 0.0

    vals = {}
    for tag, leg in (("ghost_fixed", False), ("ghost_legacy", True)):
        g = pc.PE2D(K0, dz, Nz, DX, top="robin", alpha0=K0,
                    legacy_ghost=leg)
        u = u0.copy()
        for _ in range(NSTEP):
            u = g.step(u)
        vals[tag] = float(np.max(np.abs(u)))

    c = PE2DCAB(K0, dz, Nz, DX, CAB4)
    uc = u0.copy()
    for _ in range(NSTEP):
        uc = c.step(uc)
    vals["cab4"] = float(np.max(np.abs(uc)))

    rows.append({"dz": dz, "alpha_dz": K0 * dz, **vals})
    print(f"dz={dz:5.2f} alpha dz={K0*dz:5.2f} fixed={vals['ghost_fixed']:10.3e} "
          f"zeroed={vals['ghost_legacy']:10.3e} cab4={vals['cab4']:10.3e}",
          flush=True)

out = {"k0": K0, "dx": DX, "zmax": ZMAX, "nsteps": NSTEP,
       "theta_deg": THETA, "alpha_over_k0": 1.0, "rows": rows,
       "note": ("unnormalised 30 deg plane wave, alpha = k0; a neutral row "
                "returns max|u| of order 1.  ghost_legacy records the "
                "zeroed-coupling storage (A[N-2,N-1] zeroed); ghost_fixed keeps it.")}
with open(os.path.join(DAT, "exp12_ghost_stability.json"), "w") as f:
    json.dump(out, f, indent=1)
print("wrote exp12_ghost_stability.json")
