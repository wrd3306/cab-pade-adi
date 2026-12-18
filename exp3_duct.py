# -*- coding: utf-8 -*-
"""Experiment 3 -- evaporation duct, controlled boundary comparison.

Two questions are separated here:

1. **Reference bias.**  The single-domain split-step Fourier reference has to
   project ``u(z=0)=0`` after every step; that removes a small amount of energy
   per step (about 20% over 50 km at dz = 0.25 m) and makes the reference look
   *lossier* than the physics.  An odd-extended (mirror) SSFT keeps the node at
   z = 0 exactly and is unitary apart from the top taper.  Both are compared
   here: the "4 dB offset" tracked the biased reference, not the boundary.

2. **Boundary condition.**  With the propagator, grid, launch and refractivity
   held constant, only the upper condition is changed:

   ``robin``     first-order ghost row, alpha = k0   (the standard row)
   ``adaptive``  alpha estimated from the local vertical wavenumber

   and the resulting on-axis loss is compared with the mirror reference."""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)

F = 1e9
K0 = 2 * np.pi * F / 3e8
DX = 10.0
R = 50e3
Z_ANT = 10.0
WAIST = 8.0
DZ = float(os.environ.get("DUCT_DZ", "0.25"))
NZ = int(round(800.0 / DZ))
Z = np.arange(NZ) * DZ
N = pc.evaporation_duct(Z, 30.0, 50e-6)
N2 = N ** 2

print(f"duct: dz={DZ} Nz={NZ} Zmax={NZ*DZ:.0f} m steps={int(R/DX)}", flush=True)

m0 = pc.PE2D(K0, DZ, NZ, DX, n2=N2)
u0 = m0.initial_field(Z, Z_ANT, WAIST)
peak = float(np.max(np.abs(u0)))

t0 = time.time()
ss_old = pc.SSFT(K0, DZ, NZ, DX, n2=N2, ntaper=200)
u_old, _ = ss_old.run(u0, int(R / DX))
t_old = time.time() - t0

t0 = time.time()
ss_new = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=N2, ntaper=200)
u_new, _ = ss_new.run(u0, int(R / DX))
t_new = time.time() - t0

runs = {}
for kind in ("robin", "cab"):
    t0 = time.time()
    if kind == "cab":
        import json as _json
        _des = _json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
        _c = None
        for _r in _des:
            if _r["m"] == 4:
                _c = np.array([complex(a, b) for a, b in
                               zip(_r["c_re"], _r["c_im"])])
        from pecore.cab import PE2DCAB
        m = PE2DCAB(K0, DZ, NZ, DX, _c, n2=N2)
    else:
        m = pc.PE2D(K0, DZ, NZ, DX, n2=N2, top=kind)
    u, _ = m.run(u0, int(R / DX), store=False)
    runs[kind] = (u, time.time() - t0)

d_old, d_new = pc.to_db(u_old, peak), pc.to_db(u_new, peak)
print(f"  reference power: single-domain {np.sum(np.abs(u_old)**2)/np.sum(np.abs(u0)**2):.3f}"
      f"   mirror {np.sum(np.abs(u_new)**2)/np.sum(np.abs(u0)**2):.3f}")

core0 = Z <= 40.0
wide0 = Z <= 200.0
res = {"dz": DZ, "k0": K0, "reference": {}}
for name, dref in (("single-domain SSFT", d_old), ("mirror SSFT", d_new)):
    for kind, (u, wall) in runs.items():
        d = pc.to_db(u, peak)
        core = core0 & (dref > -40.0)
        wide = wide0 & (dref > -40.0)
        r_core = float(np.sqrt(np.mean((d[core] - dref[core]) ** 2)))
        r_wide = float(np.sqrt(np.mean((d[wide] - dref[wide]) ** 2)))
        offset = float(np.mean(d[core] - dref[core]))
        print(f"  {name:20s} {kind:9s} core RMS={r_core:6.2f} dB  "
              f"0-200 RMS={r_wide:5.2f} dB  mean offset={offset:+.2f} dB  ({wall:.1f}s)")
        res["reference"].setdefault(name, {})[kind] = {
            "rms_core": r_core, "rms_200": r_wide, "offset": offset, "wall": wall}

# ---- figure -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(Z[:250], d_new[:250], "k-", lw=2, label="mirror SSFT (reference)")
ax1.plot(Z[:250], d_old[:250], "k--", lw=1.2, label="single-domain SSFT")
_labels = {"robin": "ghost row ($\\alpha=k_0$)", "cab": "CAB $m=4$"}
for kind, style in (("robin", "C0-"), ("cab", "C1--")):
    ax1.plot(Z[:250], pc.to_db(runs[kind][0], peak)[:250], style, lw=1.2,
             label=_labels[kind])
ax1.set_xlim(0, 60); ax1.set_ylim(-45, 0)
ax1.set_xlabel("Height z (m)"); ax1.set_ylabel("Propagation loss (dB, rel. launch peak)")
ax1.set_title(f"(a) Evaporation duct at 50 km (dz={DZ} m)")
ax1.grid(alpha=0.3); ax1.legend(fontsize=7)

for name, color in (("single-domain SSFT", "C3"), ("mirror SSFT", "C2")):
    vals = [res["reference"][name][k]["rms_core"] for k in ("robin",)]
    ax2.plot([0], vals, "o", color=color, label=name, ms=6)
ax2.set_xticks([0]); ax2.set_xticklabels(["ghost row ($\\alpha=k_0$)"])
ax2.set_ylabel("core RMS vs reference (dB)")
ax2.set_title("(b) Same field, two references")
ax2.grid(alpha=0.3); ax2.legend(fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp3_duct.png"), dpi=170, bbox_inches="tight", facecolor="white")
with open(os.path.join(DAT, "exp3_duct.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote", os.path.join(FIG, "exp3_duct.png"))
