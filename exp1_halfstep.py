# -*- coding: utf-8 -*-
"""Experiment 1 -- refraction split step and angular phase accuracy.

Two independent checks of the split step:

A. Refraction half step.  In a homogeneous medium of index ``n`` the envelope
   is ``exp(i k0 (n-1) x)``.  Applying ``exp(i k0 dx (n^2-1)/2)`` at *both*
   ends of the step gives twice the correct phase; the Strang-symmetric split
   uses ``exp(i k0 dx (n^2-1)/4)`` at each end.

B. Wide-angle phase.  For a plane wave at elevation ``theta`` the exact phase
   increment per step is ``k0 dx (cos theta - 1)``.  The per-pole Cayley form
   ``(1 + cR L)/(1 + cL L)`` reproduces it only when ``k0 dx`` is small; the
   residual is measured here as a function of ``dx`` and ``theta``."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
ZMAX = 200.0
NZ = int(ZMAX / DZ)
Z = np.arange(NZ) * DZ
MID = NZ // 2

out = {"k0": K0, "dz": DZ}


def halfstep_phase(n_index, dx, nst, both_full):
    m = pc.PE2D(K0, DZ, NZ, dx, n2=np.full(NZ, n_index ** 2),
                both_full_refr=both_full)
    u = np.ones(NZ, dtype=complex)
    for _ in range(nst):
        u = m.step(u)
    return float(np.angle(u[MID]))


print("=== A. refraction half step (n=1.0003, dx=5 m, 20 steps) ===")
exact = K0 * (1.0003 - 1.0) * 5.0 * 20
leg = halfstep_phase(1.0003, 5.0, 20, True)
fix = halfstep_phase(1.0003, 5.0, 20, False)
print(f"    exact phase      = {exact:.6f} rad")
print(f"    full phase (/2 x2) = {leg:.6f} rad   ratio {leg/exact:.4f}")
print(f"    Strang     (/4 x2) = {fix:.6f} rad   ratio {fix/exact:.4f}")
out["halfstep"] = {"exact": exact, "legacy": leg, "corrected": fix,
                   "legacy_ratio": leg / exact, "corrected_ratio": fix / exact}


def phase_error(theta_deg, dx, pade=pc.PADE22):
    th = np.deg2rad(theta_deg)
    kz = K0 * np.sin(th)
    m = pc.PE2D(K0, DZ, NZ, dx, pade=pade)
    u0 = np.exp(1j * kz * Z).astype(complex)
    u1 = m.step(u0.copy())
    G = u1[MID] / u0[MID]
    exact = np.exp(1j * (K0 * dx * (np.cos(th) - 1.0)))
    return float(np.angle(G / exact))


print("\n=== B. per-step phase error (rad), wide-angle Padé(2,2) ===")
dxs = [0.125, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
thetas = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
err = {(t, d): phase_error(t, d) for t in thetas for d in dxs}
for d in dxs:
    row = "  ".join(f"{err[(t, d)]:+.3e}" for t in thetas)
    print(f"    dx={d:6.3f}: {row}")

narrow_err = {(t, d): phase_error(t, d, pade=pc.NARROW) for t in thetas for d in dxs}
print("\n    narrow-angle pole at dx=1 m:",
      "  ".join(f"{narrow_err[(t,1.0)]:+.3e}" for t in thetas))
out["phase_error"] = {f"{t}_{d}": err[(t, d)] for t in thetas for d in dxs}
out["narrow_phase_error_dx1"] = {str(t): narrow_err[(t, 1.0)] for t in thetas}

# ---- figure -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.bar([0, 1], [leg / exact, fix / exact], color=["#c0504d", "#4f81bd"], width=0.5)
ax1.axhline(1.0, color="k", lw=1)
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["full phase\n(/2 at both ends)", "Strang\n(/4 at both ends)"])
ax1.set_ylabel("measured / exact refraction phase")
ax1.set_title("(a) Refraction half step, n=1.0003")
ax1.text(0, leg / exact + 0.05, f"{leg/exact:.2f}x", ha="center", fontsize=11)
ax1.text(1, fix / exact + 0.05, f"{fix/exact:.3f}x", ha="center", fontsize=11)
ax1.set_ylim(0, 2.3); ax1.grid(axis="y", alpha=0.3)

for t in thetas:
    ax2.semilogy(dxs[:5], [abs(err[(t, d)]) + 1e-12 for d in dxs[:5]], "o-", ms=4, label=f"{t:.0f}$^\\circ$")
ax2.semilogy(dxs[:5], [abs(narrow_err[(t, d)]) + 1e-12 for d in dxs[:5]], "k--", lw=1,
             label="narrow pole (30$^\\circ$)")
ax2.set_xscale("log"); ax2.set_xlabel("range step $\\Delta x$ (m)")
ax2.set_xticks([0.125, 0.25, 0.5, 1.0, 2.0])
ax2.set_xticklabels(["0.125", "0.25", "0.5", "1", "2"])
ax2.minorticks_off()
ax2.set_ylabel("|phase error| per step (rad)")
ax2.set_title("(b) Wide-angle phase error vs step size")
ax2.grid(True, which="both", alpha=0.3); ax2.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp1_halfstep_phase.png"), dpi=170, bbox_inches="tight", facecolor="white")

with open(os.path.join(DAT, "exp1_halfstep.json"), "w") as f:
    json.dump(out, f, indent=1)
print("\nwrote", os.path.join(FIG, "exp1_halfstep_phase.png"))
