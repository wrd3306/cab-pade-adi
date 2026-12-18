# -*- coding: utf-8 -*-
"""exp37b -- beam reflection through a strong negative top gradient .

A 10 m-waist beam launched at 7 deg in a homogeneous medium with a negative
gradient layer at z=85-100 m (A=-0.006, w=3 m) reaches the 100 m boundary at
about 3.1 deg by Snell's law.  The 5-30 deg CAB is therefore outside its band
at the boundary, the 2.5-30 and 1-30 CABs are inside, and the ghost row is
strongly reflecting.  The reflection is measured as

    R = sqrt((E_closed - E_tall)/E0),

where E_closed is the energy in z<=100 m at the final range in the 100 m
domain and E_tall is the same energy in a 200 m reference domain with the same
profile; the tall run removes the incident tail that has not yet left z<=100.
The control A=0 verifies that the subtraction returns a small residual.

Output: data/exp37b_beam_gradient.json.
"""
import os
import sys
import json
import time
import ast

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp37b_beam_gradient.json")
K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ

d37 = json.load(open(os.path.join(DAT, "exp37_strong_gradient.json")))
CB = {ast.literal_eval(k): np.array([complex(a, b) for a, b in zip(v["c_re"], v["c_im"])])
      for k, v in d37["designs"].items()}


def n_of(z, A, zg=85.0, w=3.0):
    return 1.0 + A * 0.5 * (1.0 + np.tanh((z - zg) / w))


def launch(z, theta, z0=50.0, waist=10.0):
    u = np.exp(-((z - z0) / waist) ** 2) * np.exp(1j * K0 * np.sin(np.deg2rad(theta)) * z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def run_closed(A, theta, band, xend, kind="cab"):
    n2 = n_of(Z, A) ** 2
    nst = int(round(xend / DX))
    if kind == "ghost":
        m = pc.PE2D(K0, DZ, NZ, DX, n2=n2, top="robin", alpha0=K0)
    else:
        m = PE2DCAB(K0, DZ, NZ, DX, CB[band], n2=n2)
    u = m.initial_field(Z, 50.0, 10.0, theta)
    p0 = float(np.sum(np.abs(u) ** 2))
    for _ in range(nst):
        u = m.step(u)
    return float(np.sum(np.abs(u) ** 2) / p0), float(np.max(np.abs(u)))


def run_tall(A, theta, xend, ZR=200.0):
    NZR = int(round(ZR / DZ))
    zr = np.arange(NZR) * DZ
    n2r = n_of(zr, A) ** 2
    nst = int(round(xend / DX))
    m = PE2DCAB(K0, DZ, NZR, DX, CB[(5.0, 30.0)], n2=n2r)
    u = m.initial_field(zr, 50.0, 10.0, theta)
    p0 = float(np.sum(np.abs(u) ** 2))
    for _ in range(nst):
        u = m.step(u)
    return float(np.sum(np.abs(u[:NZ]) ** 2) / p0), float(np.max(np.abs(u[:NZ])))


def case(A, theta, xend, bands, tag):
    Eref, mxr = run_tall(A, theta, xend)
    rows = {"A": A, "theta": theta, "xend": xend, "E_ref": Eref,
            "max_ref": mxr, "conditions": {}}
    for band in bands:
        Ecl, mx = run_closed(A, theta, band, xend)
        R = float(np.sqrt(max(Ecl - Eref, 0.0)))
        rows["conditions"][f"cab_{band[0]:g}_{band[1]:g}"] = {
            "E_closed": Ecl, "R": R, "max": mx}
        print(f"  {tag} theta={theta} A={A:+.3f} CAB {band}: R={R:.3e} "
              f"Ecl={Ecl:.3e} Eref={Eref:.3e}", flush=True)
    if tag == "neg":
        Ecl, mx = run_closed(A, theta, None, xend, kind="ghost")
        R = float(np.sqrt(max(Ecl - Eref, 0.0)))
        rows["conditions"]["ghost"] = {"E_closed": Ecl, "R": R, "max": mx}
        print(f"  {tag} theta={theta} A={A:+.3f} ghost: R={R:.3e}", flush=True)
    return rows


def main():
    t0 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "dz": DZ, "dx": DX, "Zmax_m": ZMAX,
        "z0_m": 50.0, "waist_m": 10.0,
        "layer": "n = 1 + A/2 [1+tanh((z-85)/3)]",
        "note": ("R = sqrt((E_closed - E_tall)/E0), energies in z<=100 m; "
                 "tall reference 200 m.  A=0 control at 7 deg; A=-0.006 at "
                 "7 deg reaches the boundary at about 3.1 deg."),
    }, "cases": []}
    print("== control A=0, theta=7 ==", flush=True)
    out["cases"].append(case(0.0, 7.0, 733.0,
                             [(5.0, 30.0), (2.5, 30.0)], "ctl"))
    print("== negative gradient A=-0.006, theta=7 ==", flush=True)
    out["cases"].append(case(-0.006, 7.0, 1400.0,
                             [(5.0, 30.0), (2.5, 30.0), (1.0, 30.0), (5.0, 45.0)],
                             "neg"))
    out["wall_s"] = {"total": time.time() - t0}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
