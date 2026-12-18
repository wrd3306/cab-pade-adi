# -*- coding: utf-8 -*-
"""Experiment 13 -- energy budget of the two spectral references.

The single-domain split-step Fourier reference enforces the PEC node at z = 0
by projecting u[0] = 0 after every step; the odd-extended reference carries the
node by symmetry and needs no projection.  This script records the power kept
after 50 km of the evaporation-duct case of exp3 for both, which is the number
quoted in the paper.
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DX, R, Z_ANT, WAIST = 10.0, 50e3, 10.0, 8.0
DZ = 0.25
NZ = int(round(800.0 / DZ))
Z = np.arange(NZ) * DZ
N2 = pc.evaporation_duct(Z, 30.0, 50e-6) ** 2

m0 = pc.PE2D(K0, DZ, NZ, DX, n2=N2)
u0 = m0.initial_field(Z, Z_ANT, WAIST)
p0 = float(np.sum(np.abs(u0) ** 2))
nst = int(R / DX)

old = pc.SSFT(K0, DZ, NZ, DX, n2=N2, ntaper=200)
u_old, _ = old.run(u0, nst)
p_old = float(np.sum(np.abs(u_old) ** 2) / p0)

new = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=N2, ntaper=200)
u_new, _ = new.run(u0, nst)
p_new = float(np.sum(np.abs(u_new) ** 2) / p0)

out = {"dz": DZ, "dx": DX, "range_m": R, "nsteps": nst,
       "single_domain_power_ratio": p_old,
       "odd_extended_power_ratio": p_new,
       "note": "power after 50 km divided by launched power, duct case of exp3"}
with open(os.path.join(DAT, "exp13_reference_power.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
