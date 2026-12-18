# -*- coding: utf-8 -*-
"""Figures for exp31/exp12: first-order row with the canonical assembly."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")

j31 = json.load(open(os.path.join(DAT, "exp31_ghost_assembly.json")))
j12 = json.load(open(os.path.join(DAT, "exp12_ghost_stability.json")))
j2 = json.load(open(os.path.join(DAT, "exp2_reflection.json")))

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.6, 3.0))

# (a) reflection law vs measurement
th = np.array(j2["angles"])
a1.semilogy(th, j2["R_cont"], "k-", lw=1.4, label="continuum law")
a1.semilogy(th, j2["R_disc"], "o", ms=5, mfc="none", label="exact discrete law")
meas = [j31["reflection"]["corrected"][f"{t:g}"]["R_meas"] for t in th]
a1.semilogy(th, meas, "x", ms=6, mew=1.4, label="measured (corrected row)")
a1.set_xlabel(r"elevation $\theta$ (deg)")
a1.set_ylabel(r"reflection $|R|$")
a1.set_ylim(0.2, 1.0)
a1.grid(alpha=0.25, which="both")
a1.legend(fontsize=6.8, loc="lower left")
a1.set_title("(a) first-order row: law and march", fontsize=8.5)

# (b) 100-step plane wave vs alpha*dz
rows = j12["rows"]
adz = np.array([r["alpha_dz"] for r in rows])
a2.semilogy(adz, [r["ghost_fixed"] for r in rows], "o-", ms=4,
            lw=1.2, label="corrected row")
a2.semilogy(adz, [r["ghost_legacy"] for r in rows], "s--", ms=4,
            mfc="none", lw=1.0, label="historical storage")
a2.semilogy(adz, [r["cab4"] for r in rows], "^:", ms=4,
            lw=1.0, label="CAB $m=4$")
a2.axvline(1.0, color="0.6", lw=0.8, ls="-.")
a2.set_xlabel(r"$\alpha\Delta z$")
a2.set_ylabel(r"$\max|u|$ after 100 steps")
a2.set_ylim(1e-1, 1e10)
a2.grid(alpha=0.25, which="both")
a2.legend(fontsize=6.8, loc="upper left")
a2.set_title("(b) 30$^\\circ$ plane wave, 100 steps", fontsize=8.5)

# (c) spectral radius of the full range step
sp = j31["spectrum"]
dzs = sorted(float(k[2:]) for k in sp)
corr = [sp[f"dz{d:g}"]["corrected_dx5"] for d in dzs]
leg = [sp[f"dz{d:g}"]["legacy_dx5"] for d in dzs]
a3.plot(dzs, leg, "s--", ms=5, mfc="none", lw=1.0, label="historical storage")
a3.plot(dzs, corr, "o-", ms=5, lw=1.2, label="corrected row")
a3.axhline(1.0, color="0.5", lw=0.8)
a3.set_xlabel(r"$\Delta z$ (m)")
a3.set_ylabel(r"$\max|\lambda|$ of one step")
a3.set_ylim(0.98, 1.10)
a3.grid(alpha=0.25)
a3.legend(fontsize=6.8, loc="upper right")
a3.set_title("(c) full-step spectrum, $\\Delta x=5$ m", fontsize=8.5)

fig.tight_layout(pad=0.4)
p = os.path.join(FIG, "exp31_ghost_assembly.png")
fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(FIG, "exp31_ghost_assembly.pdf"),
            bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", p)
