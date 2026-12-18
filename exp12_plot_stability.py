# -*- coding: utf-8 -*-
"""Figure for the ghost-row stability table and the long-run CAB audit.

Panel (a): max|u| after 100 unnormalised steps of a 30 deg plane wave versus
alpha dz, from exp12_ghost_stability.json (canonical assembly); the shaded band is alpha dz <= 1,
where the denominator of the discrete reflection law has a root on the unit
circle.  Panel (b): 10^5-step (12.5 km) boundary-noise run for the m = 4 CAB
against the 150 m divergence of the ghost row, from exp9_cab_audit.json.
"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")

stab = json.load(open(os.path.join(DAT, "exp12_ghost_stability.json")))
aud = json.load(open(os.path.join(DAT, "exp9_cab_audit.json")))

rows = stab["rows"]
adz = [r["alpha_dz"] for r in rows]
gh = [r["ghost_fixed"] for r in rows]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))

ax1.axvspan(0.0, 1.0, color="0.9", zorder=0)
ax1.semilogy(adz, gh, "o-", color="C3", lw=1.4, ms=6,
             label="ghost row, 100 steps")
ax1.axvline(1.0, color="k", ls="--", lw=1.0)
ax1.text(0.46, 2e6, r"$\alpha\Delta z\leq1$" "\n" "pole on $|z|=1$",
         fontsize=8, ha="center")
ax1.set_xlabel(r"$\alpha\,\Delta z$")
ax1.set_ylabel(r"$\max|u|$ after 100 steps")
ax1.set_ylim(1e-1, 1e9)
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(fontsize=8, loc="lower right")
ax1.set_title("(a) Ghost row: growth versus vertical step")

mx = aud["stability"]["cab4"]["max_hist"]
rng = np.arange(len(mx)) * 2000 * aud["config"]["dx"]
ax2.semilogy(rng, np.maximum(mx, 1e-12), "C2-", lw=1.5,
             label="CAB $m=4$, 100 000 steps")
ax2.axhline(1.0, color="0.4", lw=0.8, ls=":")
ax2.text(300, 1.4, "launch level", fontsize=7, color="0.35")
ax2.annotate("ghost row:\n$1\\rightarrow6\\times10^{16}$\nwithin 150 m",
             xy=(150, 3e-4), xytext=(2600, 2e-2), fontsize=8,
             arrowprops=dict(arrowstyle="->", lw=0.8))
ax2.set_xlabel("Range (m)")
ax2.set_ylabel("max $|u|$")
ax2.set_xlim(0, 13000)
ax2.set_ylim(1e-5, 1e2)
ax2.grid(True, which="both", alpha=0.3)
ax2.legend(fontsize=8, loc="upper right")
ax2.set_title("(b) Long-run stability with boundary noise")

fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp12_stability.png"), dpi=170,
            bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(FIG, "exp12_stability.png"))
