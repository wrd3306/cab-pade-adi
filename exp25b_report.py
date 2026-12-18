# -*- coding: utf-8 -*-
"""exp25b -- metrics of the Ny-convergence study (companion to exp25).

Reads ``exp25_ny_convergence.json`` (written incrementally by
``exp25_ny_convergence.py``) and evaluates, for every cross-range resolution,
the CAB core / lee / full-height error against the tall-domain run at the same
Ny, plus the change of the 12 km loss profile across Ny.  Writes the results
back into the same JSON under ``metrics`` and ``cross_Ny`` so the paper
numbers come from one file.

Run this after ``exp25_ny_convergence.py`` has finished (or on the completed
runs if it is still going).
"""
import os
import sys
import json
import numpy as np

DAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.path.join(DAT, "exp25_ny_convergence.json")

H0, DZ, ZMAX = 150.0, 0.1, 400.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ

d = json.load(open(OUT))
runs = d["runs"]
# only Ny levels whose two runs are present and complete
nys = sorted([int(k) for k, v in runs.items()
              if "tall" in v and "cab" in v and len(v["tall"]["power_z"]) == NZ
              and len(v["cab"]["power_z"]) == NZ])
print("completed Ny levels:", nys)

metrics, cross = {}, {}
ref = None
for ny in nys:
    r = runs[str(ny)]
    pref = np.asarray(r["tall"]["power_z"])
    db_ref = 10 * np.log10(pref / pref.max() + 1e-30)
    core = db_ref > -20.0
    lee = (Z < H0) & (db_ref > -50.0) & (db_ref <= -5.0)
    full = db_ref > -40.0
    p = np.asarray(r["cab"]["power_z"])
    db = 10 * np.log10(p / pref.max() + 1e-30)
    row = {"masks": {"core": int(core.sum()), "lee": int(lee.sum()),
                     "full": int(full.sum())}}
    for kname, mask in (("core", core), ("lee", lee), ("full", full)):
        row[f"rms_{kname}_dB"] = float(np.sqrt(
            np.mean((db[mask] - db_ref[mask]) ** 2)))
    metrics[str(ny)] = row
    if ny == max(nys):
        ref = db_ref
        refmask = ref > -40.0

if ref is not None:
    for ny in nys:
        if ny == max(nys):
            continue
        p = np.asarray(runs[str(ny)]["tall"]["power_z"])
        db = 10 * np.log10(p / p.max() + 1e-30)
        cross[str(ny)] = {
            "rms_profile_vs_Ny64_dB": float(np.sqrt(
                np.mean((db[refmask] - ref[refmask]) ** 2))),
            "n_points": int(refmask.sum())}

change = {}
if "32" in metrics and "64" in metrics:
    change = {k: float(abs(metrics["64"][f"rms_{k}_dB"]
                           - metrics["32"][f"rms_{k}_dB"]))
              for k in ("core", "lee", "full")}

d["metrics"] = metrics
d["cross_Ny"] = cross
d["change_32_to_64_dB"] = change
with open(OUT, "w") as f:
    json.dump(d, f, indent=1)

print("\nboundary metrics against the tall run at the same Ny")
for ny in nys:
    m = metrics[str(ny)]
    print(f"  Ny={ny:2d}: core={m['rms_core_dB']:.3f}  "
          f"lee={m['rms_lee_dB']:.3f}  full={m['rms_full_dB']:.3f} dB")
print("cross-Ny profile change of the tall reference")
for ny in sorted(cross, key=int):
    print(f"  Ny={int(ny):2d} vs Ny=64: {cross[ny]['rms_profile_vs_Ny64_dB']:.3f} dB")
print("change Ny=32 -> 64:", change)
