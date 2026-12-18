# -*- coding: utf-8 -*-
"""Experiment 4 -- angular accuracy on a resolved grid, one metric.

For each elevation angle the same beam is marched with

  * the narrow-angle Taylor pole (alpha = 1/2, b = 0),
  * the Collins [2/2] Padé pair,

and compared with the odd-extended split-step Fourier reference.  Two numbers
are reported for every run, with the same window for both propagators:

  ``dtheta``  beam-peak angle error (deg), from the vertical wavenumber
              spectrum of the final slice;
  ``rms``     RMS difference of the propagation-loss curves inside the
              main-lobe window (|z - z_peak| <= 2 waist, reference above
              -30 dB).

The grid resolves the beam: ``k_z dz <= 0.5`` at 30 deg, and ``dx`` is chosen
from the phase-error criterion of exp1 (<= 0.01 rad per step).
"""
import os, sys, json, time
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
DZ = 0.05
ZMAX = 400.0
NZ = int(ZMAX / DZ)
DX = 0.125
R = 500.0
Z = np.arange(NZ) * DZ
Z0 = 100.0
WAIST = 20.0
ANGLES = [0, 5, 10, 15, 20, 25, 30]

print(f"angle accuracy: dz={DZ} (k_z dz@30={K0*np.sin(np.deg2rad(30))*DZ:.2f}), "
      f"dx={DX}, R={R} m, Zmax={ZMAX}")

res = {"dz": DZ, "dx": DX, "R": R, "angles": ANGLES, "results": {}}
theta_hat = {}
for label, pade in (("narrow", pc.NARROW), ("wide", pc.PADE22)):
    t0 = time.time()
    th_err, rms_v = [], []
    for th in ANGLES:
        m = PE2DStretched(K0, DZ, NZ, DX, ncap=20, pade=pade)
        u0 = m.initial_field(Z, Z0, WAIST, th)
        peak0 = float(np.max(np.abs(u0)))
        ss = pc.SSFTDirichlet(K0, DZ, NZ, DX, ntaper=120)
        us, _ = ss.run(u0, int(R / DX))
        u = m.run(u0, int(R / DX))
        dref = pc.to_db(us, peak0)
        d = pc.to_db(u, peak0)
        th_hat = pc.peak_angle_deg(u, Z, K0)
        i_pk = int(np.argmax(dref))
        half = 2 * WAIST
        msk = (np.abs(Z - Z[i_pk]) <= half) & (dref > -30.0)
        rms = float(np.sqrt(np.mean((d[msk] - dref[msk]) ** 2)))
        th_err.append(float(th_hat - th))
        rms_v.append(rms)
        print(f"  {label:6s} theta={th:2d}: peak={th_hat:6.2f} (err {th_hat-th:+.2f})  RMS={rms:6.2f} dB")
    res["results"][label] = {"dtheta": th_err, "rms": rms_v}
    print(f"  {label} wall {time.time()-t0:.1f}s")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))
for label, style in (("narrow", "o--"), ("wide", "s-")):
    ax1.plot(ANGLES, res["results"][label]["dtheta"], style, ms=5, label=label)
    ax2.plot(ANGLES, [max(v, 1e-3) for v in res["results"][label]["rms"]], style, ms=5, label=label)
ax1.axhline(0, color="k", lw=0.8); ax1.set_xlabel("launch elevation (deg)")
ax1.set_ylabel("beam-peak angle error (deg)"); ax1.grid(alpha=0.3); ax1.legend()
ax1.set_title("(a) Angle error, same metric")
ax2.set_yscale("log"); ax2.set_xlabel("launch elevation (deg)")
ax2.set_ylabel("RMS in main-lobe window (dB)"); ax2.grid(True, which="both", alpha=0.3)
ax2.legend(); ax2.set_title("(b) Same setup, one RMS window")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp4_angle.png"), dpi=170, bbox_inches="tight", facecolor="white")
with open(os.path.join(DAT, "exp4_angle.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote", os.path.join(FIG, "exp4_angle.png"))
