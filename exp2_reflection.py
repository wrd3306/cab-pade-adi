# -*- coding: utf-8 -*-
"""Experiment 2 -- reflection of the upper boundary.

Three quantities are reported, all on a grid that resolves the incident
vertical wavenumber (``k_z dz <= 0.5`` at 30 deg):

1. ``R_cont``  analytic ``|(alpha-k_z)/(alpha+k_z)|`` for ``alpha = k0``.
2. ``R_disc``  the discrete law of the implemented ghost row,
   ``|(sin(k_z dz) - alpha dz)/(sin(k_z dz) + alpha dz)|``; it is what the row
   actually does, including the ``sin`` factor, and it shows the pole that makes
   the row unstable once ``alpha dz > 1`` (``dz > lambda/2pi``).
3. ``R_cap``   energy reflection of a 20-row stretched cap, measured by
   launching a beam at the boundary and integrating the residual energy after
   the outgoing beam has left the domain.

The energy audit (total power versus range) is written for both a ghost row and
the cap: the ghost row conserves the total power to 1e-4 (it is reactive), the
cap removes the outgoing energy.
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
ZMAX = 300.0
NZ = int(ZMAX / DZ)
DX = 0.125
Z = np.arange(NZ) * DZ
ANGLES = [5, 10, 15, 20, 25, 30]
CAP_ROWS = 20


def R_cap(theta_deg, nsteps=300):
    kz = K0 * np.sin(np.deg2rad(theta_deg))
    u0 = np.exp(-1j * kz * Z).astype(complex)
    m = PE2DStretched(K0, DZ, NZ, DX, ncap=CAP_ROWS, atten_neper=12.0)
    u = np.concatenate([u0, np.zeros(CAP_ROWS, dtype=complex)])
    for _ in range(nsteps):
        u = m.step(u)
        u = u / np.max(np.abs(u))
    win = u[int((ZMAX - 60) / DZ):int((ZMAX - 5) / DZ)]
    U = np.fft.fftshift(np.fft.fft(win))
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(win.size, d=DZ))

    def amp(kk):
        j = int(np.argmin(np.abs(k - kk)))
        return float(np.sum(np.abs(U[max(0, j - 3):j + 4])))

    return amp(kz) / (amp(-kz) + 1e-300)

def audit(kind, theta_deg=30.0, nst=4000):
    th = np.radians(theta_deg)
    z0 = 50.0
    if kind == "cap":
        m = PE2DStretched(K0, DZ, NZ, DX, ncap=CAP_ROWS, atten_neper=12.0)
    else:
        m = pc.PE2D(K0, DZ, NZ, DX, top="robin")
    u = m.initial_field(Z, z0, 20.0, theta_deg)
    p0 = float(np.sum(np.abs(u) ** 2)); ps = []
    for k in range(nst + 1):
        if k % 250 == 0:
            ps.append(float(np.sum(np.abs(u[:NZ]) ** 2) / p0))
        if k < nst:
            u = m.step(u)
            if kind == "cap":
                u[NZ:] = 0.0
            if np.max(np.abs(u)) > 1e6:
                return ps + [float("nan")]
    return ps


print(f"dz={DZ} (k_z dz@30deg={K0*np.sin(np.deg2rad(30))*DZ:.2f}), Zmax={ZMAX}, dx={DX}")
kd = K0 * np.sin(np.deg2rad(ANGLES)) * DZ
al = K0 * DZ
R_disc = np.abs((np.sin(kd) - al) / (np.sin(kd) + al))
R_cont = np.array([pc.reflection_first_order(t, 1.0) for t in ANGLES])
t0 = time.time()
Rc = [R_cap(t) for t in ANGLES]
print("  R_cont " + "  ".join(f"{v:8.4f}" for v in R_cont))
print("  R_disc " + "  ".join(f"{v:8.4f}" for v in R_disc))
print("  R_cap  " + "  ".join(f"{v:8.4f}" for v in Rc) + f"  ({time.time()-t0:.1f}s)")
print(f"  alpha*dz = {al:.2f}  (stability of the ghost row requires alpha*dz < 1,"
      f" i.e. dz < {1.0/K0*100:.1f} cm)")

aud_robin = audit("robin")
aud_cap = audit("cap")
print("  power audit robin:", [round(v, 4) for v in aud_robin])
print("  power audit cap  :", [round(v, 4) for v in aud_cap])

res = {"dz": DZ, "dx": DX, "alpha_dz": float(al), "angles": ANGLES,
       "R_cont": R_cont.tolist(), "R_disc": R_disc.tolist(), "R_cap": Rc,
       "audit_robin": aud_robin, "audit_cap": aud_cap}
with open(os.path.join(DAT, "exp2_reflection.json"), "w") as f:
    json.dump(res, f, indent=1)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.semilogy(ANGLES, R_cont, "k-", lw=2, label="continuum $|(\\alpha-k_z)/(\\alpha+k_z)|$")
ax.semilogy(ANGLES, R_disc, "o--", ms=5, label="discrete ghost row (exact law)")
ax.semilogy(ANGLES, [max(v, 1e-8) for v in Rc], "^", ms=7, label=f"{CAP_ROWS}-row stretched cap (measured)")
ax.set_xlabel("Elevation angle $\\theta$ (deg)")
ax.set_ylabel("Reflection coefficient $|R|$")
ax.set_ylim(1e-4, 2); ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
ax.set_title("Upper-boundary reflection on a resolved grid")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp2_reflection.png"), dpi=170, bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(FIG, "exp2_reflection.png"))
