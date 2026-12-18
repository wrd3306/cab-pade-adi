# -*- coding: utf-8 -*-
"""Figure for exp35: DtN versus CAB reflection and clean per-step cost."""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
d = json.load(open(os.path.join(DAT, "exp35_dtn_benchmark.json")))
t = json.load(open(os.path.join(DAT, "exp35b_dtn_timing.json")))
angles = d["config"]["angles_deg"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
for kind, col, lab in (("ghost", "0.5", "ghost row"),
                       ("cab4", "C0", "CAB $m=4$"),
                       ("cab6", "C1", "CAB $m=6$"),
                       ("dtn", "C3", "DtN (scalar FIR, $K=128$)")):
    R = np.array([d["runs"][f"{kind}_{th}"]["R_meas"] for th in angles])
    a1.semilogy(angles, R, "o-", color=col, ms=4, lw=1.0, label=lab)
a1.set_xlabel(r"elevation $\theta$ (deg)")
a1.set_ylabel(r"measured reflection $R$")
a1.set_xticks(angles)
a1.grid(alpha=0.25, which="both")
a1.legend(fontsize=6.0)
a1.set_title("(a) same beam, same grid", fontsize=8)

ks = ["ghost", "cab4", "cab6", "dtn"]
labs = ["ghost", "CAB4", "CAB6", "DtN"]
vals = [t["per_step"][k]["ms_per_step"] for k in ks]
a2.bar(range(len(ks)), vals, color=["0.5", "C0", "C1", "C3"])
a2.set_xticks(range(len(ks)))
a2.set_xticklabels(labs, fontsize=7)
a2.set_ylabel("ms per range step ($N_z=2000$, $20^\\circ$)")
a2.set_title("(b) clean cost per step", fontsize=8)
a2.grid(alpha=0.25, axis="y")
fig.tight_layout(pad=0.4)
p = os.path.join(FIG, "exp35_dtn_comparison.png")
fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", p)
