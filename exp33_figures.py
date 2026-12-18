# -*- coding: utf-8 -*-
"""Figure for exp33 (worst-case stability runs)."""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
d = json.load(open(os.path.join(DAT, "exp33_worst_stability.json")))
runs = d["runs"]
NSTEP = d["config"]["nsteps"]
styles = {"boundary_random": ("C0", "-", "boundary noise"),
          "boundary_spike": ("C2", "-.", "boundary spike"),
          "multimode_up": ("C3", "--", "modes $1^\\circ$--$60^\\circ$"),
          "multimode_pm": ("C4", ":", "modes $\\pm60^\\circ$"),
          "downgoing_m5_m30": ("C5", (0, (3, 1, 1, 1)), "downgoing $-5^\\circ$--$-30^\\circ$"),
          "leading_sv": ("C1", "-", "leading singular vector")}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
for ax, m in zip(axes, (4, 6)):
    for kind, (col, ls, lab) in styles.items():
        rec = runs.get(f"{kind}_m{m}")
        if rec is None:
            continue
        h = np.asarray(rec["hist"], dtype=float)
        if h.ndim != 2 or h.shape[1] < 2 or h.shape[0] == 0:
            continue
        ax.semilogy(h[:, 0], np.maximum(h[:, 1], 1e-6), color=col,
                    linestyle=ls, lw=1.1, label=lab)
    ax.axhline(1.0, color="0.4", lw=0.6, ls=":")
    ax.set_xlabel("range step")
    ax.set_ylabel(r"column energy $E/E_0$")
    ax.set_title(f"({'a' if m == 4 else 'b'}) CAB $m={m}$", fontsize=8)
    ax.set_xlim(0, NSTEP)
    ax.set_ylim(1e-5, 1e6)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=5.0, loc="lower left", ncol=1)
fig.tight_layout(pad=0.4)
p = os.path.join(FIG, "exp33_worst_stability.png")
fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", p)
