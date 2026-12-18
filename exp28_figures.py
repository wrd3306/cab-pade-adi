# -*- coding: utf-8 -*-
"""Four-panel domain-height figure from exp28_zmax_sensitivity.json."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
j = json.load(open(os.path.join(DAT, "exp28_zmax_sensitivity.json")))

Z = np.array([60.0, 100.0, 150.0, 200.0, 400.0, 800.0])
zs = [f"{z:g}" for z in Z]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))
for row, (part, title, zl) in enumerate((
        ("partA_coarse_dz0p25", r"$\Delta z=0.25$ m", Z),
        ("partB_resolved_dz0p05", r"$\Delta z=0.05$ m", Z))):
    p = j[part]
    ref = p["reference"]["loss_on_axis_50km_dB"]
    for b, col, lab in (("ghost", "C3", "ghost row"), ("cab", "C0", "CAB $m=4$")):
        runs = p["runs"][b]
        loss = [runs[k]["loss_on_axis_50km_dB"] for k in zs]
        core = [runs[k]["rms_core_dB"] for k in zs]
        axs[row, 0].semilogx(Z, loss, "o-", color=col, ms=4, lw=1.1, label=lab)
        axs[row, 1].semilogx(Z, core, "o-", color=col, ms=4, lw=1.1, label=lab)
    axs[row, 0].axhline(ref, color="0.5", ls="--", lw=0.9,
                       label=f"converged ({ref:.2f} dB)")
    axs[row, 0].set_ylabel("50 km on-axis loss (dB)")
    axs[row, 1].set_ylabel("core RMS vs converged (dB)")
    for c in (0, 1):
        axs[row, c].set_xlabel(r"$Z_{\max}$ (m)")
        axs[row, c].set_xticks(Z)
        axs[row, c].set_xticklabels(zs, fontsize=6.5)
        axs[row, c].xaxis.set_minor_locator(plt.NullLocator())
        axs[row, c].grid(alpha=0.25, which="both")
        axs[row, c].legend(fontsize=6.2, loc="best")
    axs[row, 0].set_title(f"({'ab'[row]}) loss, {title}", fontsize=8.5)
    axs[row, 1].set_title(f"({'cd'[row]}) core error, {title}", fontsize=8.5)
fig.tight_layout(pad=0.5)
p = os.path.join(FIG, "exp28_zmax.png")
fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(FIG, "exp28_zmax.pdf"),
            bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", p)
