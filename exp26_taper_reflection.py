# -*- coding: utf-8 -*-
"""exp26 -- calibration of the odd-extension taper used by the SSFT reference.

The odd-extended split-step Fourier reference carries a ``cos^2`` taper at the
two far ends of the doubled domain.  That absorber is the yardstick against
which the duct comparisons are scored, so this experiment measures its
reflection.

Setup is the beam of exp9 (1 GHz, dz = 0.05 m, dx = 0.125 m, Zmax = 100 m,
beam waist 10 m launched from 50 m, elevation 5-30 deg), marched until the
beam centre is four waists above the top.  The residual power fraction at
that range is ``R_ref^2`` for the taper: the incident beam has left, and
whatever remains has been returned by the absorber (or has wrapped around the
periodic transform).  The measurement is repeated for taper lengths of 50,
100, 200 and 400 rows, for the odd-extended and the single-domain reference,
and for an anechoic control (no taper: the wrap-around floor).

Output: ``data/exp26_taper_reflection.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp26_taper_reflection.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ, DX, ZMAX = 0.05, 0.125, 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ
Z0, WAIST = 50.0, 10.0
ANG = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]


def nsteps_for(theta_deg, margin=4.0 * WAIST):
    x_end = (ZMAX + margin - Z0) / np.tan(np.deg2rad(theta_deg))
    return int(np.ceil(x_end / DX))


def launch(theta_deg):
    kz = K0 * np.sin(np.deg2rad(theta_deg))
    return (np.exp(-((Z - Z0) / WAIST) ** 2) * np.exp(1j * kz * Z)).astype(complex)


out = {"config": {"f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "Zmax_m": ZMAX,
                  "Nz": NZ, "z0_m": Z0, "waist_m": WAIST,
                  "angles_deg": ANG,
                  "note": ("R_ref = sqrt(residual power / launched power) "
                           "after the beam centre is 4 waists above Zmax; "
                           "this is the reflection of the taper that closes "
                           "the odd-extended SSFT reference")},
       "odd_extended": {}, "single_domain": {}, "wall_s": {}}


def main():
    t00 = time.time()
    for ntaper in (50, 100, 200, 400):
        rows = {}
        for th in ANG:
            nst = nsteps_for(th)
            u0 = launch(th)
            p0 = float(np.sum(np.abs(u0) ** 2))
            ref = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=np.ones(NZ),
                                   ntaper=ntaper)
            u, _ = ref.run(u0, nst)
            pres = float(np.sum(np.abs(u) ** 2) / p0)
            # single-domain reference (PEC projection, taper at one end only)
            s = pc.SSFT(K0, DZ, NZ, DX, n2=np.ones(NZ), ntaper=ntaper, Zs=0.0)
            us, _ = s.run(u0, nst)
            press = float(np.sum(np.abs(us) ** 2) / p0)
            rows[f"{th:g}"] = {"nsteps": nst, "x_end_m": nst * DX,
                               "R_ref_odd": float(np.sqrt(pres)),
                               "R_ref_single": float(np.sqrt(press))}
        out["odd_extended"][str(ntaper)] = rows
        print(f"ntaper={ntaper}: R_ref(odd) = "
              + "  ".join(f"{th:g}deg {rows[f'{th:g}']['R_ref_odd']:.2e}"
                          for th in ANG), flush=True)
    # control: no taper at all -> periodic wrap-around floor
    rows = {}
    for th in ANG:
        nst = nsteps_for(th)
        u0 = launch(th)
        p0 = float(np.sum(np.abs(u0) ** 2))
        ref = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=np.ones(NZ), ntaper=0)
        u, _ = ref.run(u0, nst)
        rows[f"{th:g}"] = {"nsteps": nst,
                           "R_ref_odd": float(np.sqrt(
                               np.sum(np.abs(u) ** 2) / p0))}
    out["no_taper"] = rows
    print("no taper: R(wrap) = "
          + "  ".join(f"{th:g}deg {rows[f'{th:g}']['R_ref_odd']:.2e}"
                      for th in ANG))
    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
