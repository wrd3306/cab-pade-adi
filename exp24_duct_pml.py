# -*- coding: utf-8 -*-
"""exp24 -- stretched-coordinate (PML) cap versus the CAB in a 2-D duct.

A cap thin enough to be cheap is a poor low-elevation absorber.  This
experiment measures that trade-off in a case where the boundary actually
matters: the shallow evaporation duct of Section VI-F (Zmax = 100 m), with the
same odd-extended SSFT reference.

Conditions compared (all with the same solver and grid):
  * first-order ghost row, alpha = k0 (the standard alpha rule of the paper);
  * compact absorbing boundary m = 4;
  * stretched-coordinate cap of 20, 40, 80 and 160 rows (the standard
    complex-coordinate PML of the one-way equation, quadratic onset, 12
    nepers one-way attenuation).
Reported per condition: core RMS against the reference, full-height RMS,
retained power fraction, final peak amplitude.

Output: ``data/exp24_duct_pml.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp24_duct_pml.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
RMAX = 5000.0
ZTOP_PHYS = 100.0
NZ = int(round(ZTOP_PHYS / DZ))
Z = np.arange(NZ) * DZ
NSTEP = int(round(RMAX / DX))
Z_ANT, WAIST = 10.0, 8.0
N2 = pc.evaporation_duct(Z, 30.0, 50e-6) ** 2

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = next(np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
            for r in DES if r["m"] == 4)

out = {"config": {"f_Hz": 1e9, "k0": K0, "dz": DZ, "dz_over_lambda_2pi": DZ / (2 * np.pi / K0),
                  "dx": DX, "Zmax_m": ZTOP_PHYS, "Nz": NZ, "range_m": RMAX,
                  "duct_m": 30.0, "strength_ppm": 50, "z_antenna_m": Z_ANT,
                  "waist_m": WAIST, "ntaper": 200,
                  "alpha_rule": "alpha = k0 for the ghost row, everywhere",
                  "cab_m": 4, "cap_atten_neper": 12.0},
       "reference": {}, "conditions": {}, "wall_s": {}}


def launch():
    u = pc.PE2D(K0, DZ, NZ, DX, n2=N2).initial_field(Z, Z_ANT, WAIST)
    return u, float(np.max(np.abs(u)))


def metrics(u, dref, core, peak, p0):
    d = pc.to_db(u[:NZ], peak)
    pr = float(np.sum(np.abs(u[:NZ]) ** 2) / p0)
    return {"rms_core_dB": float(np.sqrt(np.mean((d[core] - dref[core]) ** 2))),
            "rms_full_dB": float(np.sqrt(np.mean((d - dref) ** 2))),
            "power_ratio": pr,
            "max_amp_final": float(np.max(np.abs(u[:NZ])))}


def main():
    t00 = time.time()
    u0, peak = launch()
    p0 = float(np.sum(np.abs(u0) ** 2))

    print("== odd-extended SSFT reference ==", flush=True)
    t0 = time.time()
    ref = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=N2, ntaper=200)
    uref, _ = ref.run(u0, NSTEP)
    dref = pc.to_db(uref, peak)
    dref_full = dref.copy()
    # core mask: z <= 40 m and reference above -40 dB
    core = (Z <= 40.0) & (dref_full > -40.0)
    out["reference"] = {"power_ratio": float(np.sum(np.abs(uref) ** 2) / p0),
                        "n_core_points": int(core.sum()),
                        "z_core_max_m": 40.0, "dB_floor": -40.0,
                        "wall_s": time.time() - t0}
    out["wall_s"]["reference"] = time.time() - t0
    print(f"  reference power ratio {out['reference']['power_ratio']:.4f}, "
          f"core points {core.sum()} ({time.time()-t0:.1f}s)", flush=True)

    conds = {}
    # ---- ghost row, alpha = k0 ------------------------------------------
    for tag, make in (
            ("ghost", lambda: pc.PE2D(K0, DZ, NZ, DX, n2=N2, top="robin",
                                      alpha0=K0)),
            ("cab4", lambda: PE2DCAB(K0, DZ, NZ, DX, CAB4, n2=N2)),
            ("cap20", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=20, n2=N2,
                                            atten_neper=12.0)),
            ("cap20a6", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=20, n2=N2,
                                              atten_neper=6.0)),
            ("cap40", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=40, n2=N2,
                                            atten_neper=12.0)),
            ("cap60", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=60, n2=N2,
                                            atten_neper=12.0)),
            ("cap80", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=80, n2=N2,
                                            atten_neper=12.0)),
            ("cap120", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=120, n2=N2,
                                             atten_neper=12.0)),
            ("cap160", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=160, n2=N2,
                                             atten_neper=12.0)),
            ("cap240", lambda: PE2DStretched(K0, DZ, NZ, DX, ncap=240, n2=N2,
                                             atten_neper=12.0))):
        t0 = time.time()
        m = make()
        u = u0.copy()
        if m.Nz > NZ if hasattr(m, "Nz") else False:
            u = np.concatenate([u, np.zeros(m.Nz - NZ, dtype=complex)])
        for _ in range(NSTEP):
            u = m.step(u)
        r = metrics(u, dref, core, peak, p0)
        if tag in ("ghost", "cab4"):
            r["ncap"] = 0
            r["atten_neper"] = None
        else:
            r["ncap"] = int(tag[3:].split("a")[0])
            r["atten_neper"] = 6.0 if "a6" in tag else 12.0
        r["wall_s"] = time.time() - t0
        conds[tag] = r
        out["wall_s"][tag] = r["wall_s"]
        print(f"  {tag:7s}: core RMS {r['rms_core_dB']:.3f} dB, "
              f"full {r['rms_full_dB']:.3f} dB, power {r['power_ratio']:.4f}, "
              f"max|u| {r['max_amp_final']:.3f} ({time.time()-t0:.1f}s)",
              flush=True)

    out["conditions"] = conds
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
