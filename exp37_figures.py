# -*- coding: utf-8 -*-
"""Figure for exp37 (strong gradient adjacent to the upper boundary)."""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
d = json.load(open(os.path.join(DAT, "exp37_strong_gradient.json")))
As = d["config"]["A_list"]
x = 1e3 * np.array(As)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.2))
for band, col, lab in (((5.0, 30.0), "C0", "CAB 5-30"),
                       ((2.5, 30.0), "C1", "CAB 2.5-30"),
                       ((1.0, 30.0), "C2", "CAB 1-30"),
                       ((5.0, 45.0), "C3", "CAB 5-45")):
    key = f"cab_{band[0]:g}_{band[1]:g}"
    a1.plot(x, [d["cases"][str(A)][key]["core_rms_dB"] for A in As], "o-",
            color=col, ms=4, lw=1.0, label=lab)
a1.plot(x, [d["cases"][str(A)]["ghost"]["core_rms_dB"] for A in As], "s--",
        color="0.4", ms=4, lw=1.0, label="ghost")
a1.axhline(0.0, color="0.7", lw=0.6)
a1.set_xlabel(r"top-layer index increment $A$ ($\times10^{-3}$)")
a1.set_ylabel("core RMS vs tall reference (dB)")
a1.set_title("(a) duct core error", fontsize=8)
a1.grid(alpha=0.25)
a1.legend(fontsize=5.6, loc="upper left")

# gain from widening the lower band edge below 5 deg
for band, col, lab in (((2.5, 30.0), "C1", "5-30 $\\to$ 2.5-30"),
                       ((1.0, 30.0), "C2", "5-30 $\\to$ 1-30")):
    key = f"cab_{band[0]:g}_{band[1]:g}"
    gain = [d["cases"][str(A)]["cab_5_30"]["core_rms_dB"]
            - d["cases"][str(A)][key]["core_rms_dB"] for A in As]
    a2.plot(x, gain, "o-", color=col, ms=4, lw=1.0, label=lab)
a2.axhline(0.0, color="0.4", lw=0.6, ls=":")
a2.set_xlabel(r"top-layer index increment $A$ ($\times10^{-3}$)")
a2.set_ylabel("core-RMS gain (dB)")
a2.set_title("(b) gain from lowering the band edge", fontsize=8)
a2.grid(alpha=0.25)
a2.legend(fontsize=6.0, loc="upper right")
fig.tight_layout(pad=0.4)
p = os.path.join(FIG, "exp37_strong_gradient.png")
fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", p)
