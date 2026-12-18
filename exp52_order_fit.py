# -*- coding: utf-8 -*-
"""exp52 -- dB-form order fit and m=2..10 residuals.

The exponential form 1.19 exp(-1.43 m) implies 12.4 dB/order and is off by
2.5 dB at m=2 and 2.2 dB at m=6.  The exponential was fitted to all nine
points m=2..10, including the search-limited m=8..10 designs, while the
13.6 dB/order is the local rate of the m=2..7 designs.

This script refits in dB on the five-point range m=2..6,

    level(dB) = a + b m,      (calibrated on m=2..6; m=7 checked),
    level(dB) = a + b m + c m^2   (only as a diagnostic, not used in the text),

and tabulates the residual (actual minus fit) for m=2..10.  The same data
are used for Fig. 1, which adds the fitted line over m=2..7.

Output: ``data/exp52_order_fit.json``,
        ``figures/exp52_order_fit.png/.pdf`` (Fig. 1)."""
import os
import sys
import json

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(DAT, "exp52_order_fit.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
NU = K0 * DZ
BAND = (5.0, 30.0)
TH = np.linspace(BAND[0], BAND[1], 4001)
KD = NU * np.sin(np.deg2rad(TH))

ORDER = json.load(open(os.path.join(DAT, "cab_order_convergence.json")))
E40 = json.load(open(os.path.join(DAT, "exp40_baselines.json")))
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in
                         zip(r["c_re"], r["c_im"])]) for r in DES}


def R_ghost(alpha):
    def f(kd):
        x = np.sin(kd)
        a = alpha * DZ
        return np.abs(x - a) / np.abs(x + a)
    return f


def main():
    m = np.array([r["m"] for r in ORDER["designs"]], dtype=float)
    R = np.array([r["maxR"] for r in ORDER["designs"]], dtype=float)
    L = np.array([r["maxR_dB"] for r in ORDER["designs"]], dtype=float)

    # ---- dB-form linear fit, calibrated on m=2..6 ------------------------
    sel = (m >= 2) & (m <= 6)
    slope, intercept = np.polyfit(m[sel], L[sel], 1)
    fit = intercept + slope * m
    resid = L - fit
    ss_res = float(np.sum((L[sel] - fit[sel]) ** 2))
    ss_tot = float(np.sum((L[sel] - L[sel].mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    # standard error of the slope
    x = m[sel]
    dof = int(sel.sum() - 2)
    s2 = ss_res / dof
    se_slope = float(np.sqrt(s2 / np.sum((x - x.mean()) ** 2)))

    # local rates from m to m+1
    local = []
    for i in range(len(m) - 1):
        local.append({"m": int(m[i]), "m_next": int(m[i + 1]),
                      "rate_dB_per_order": float(L[i] - L[i + 1])})

    # the old all-points exponential, kept for the record
    slope_e, inter_e = np.polyfit(m, np.log(R), 1)
    exp_all = {"C": float(np.exp(inter_e)), "a_per_order": float(-slope_e),
               "factor_per_order": float(np.exp(-slope_e)),
               "a_dB_per_order": float(-slope_e * 20 / np.log(10)),
               "residual_dB": [float(Li - 20 * np.log10(np.exp(inter_e)
                                                         - slope_e * mi))
                               for mi, Li in zip(m, L)]}

    # diagnostic quadratic on m=2..7 (not used)
    sel7 = m <= 7
    q = np.polyfit(m[sel7], L[sel7], 2)

    out = {
        "config": {"band_deg": list(BAND), "nu": NU,
                   "source": "cab_order_convergence.json"},
        "data": [{"m": int(mi), "maxR": float(Ri), "level_dB": float(Li)}
                 for mi, Ri, Li in zip(m, R, L)],
        "fit": {
            "form": "level_dB = a + b*m (ordinary least squares)",
            "range": "m = 2..6",
            "a_dB": float(intercept), "b_dB_per_order": float(slope),
            "b_se_dB_per_order": se_slope,
            "R2_dB": float(r2),
            "max_abs_residual_in_range_dB": float(np.max(np.abs(resid[sel]))),
            "note": ("m=7 lies 0.12 dB from the line and is inside the "
                     "13.6 dB/order regime; m=8..10 are search-limited and "
                     "depart from the line.  The fit is not used for m>=8."),
        },
        "residuals": [{"m": int(mi), "actual_dB": float(Li),
                       "fit_dB": float(fi), "residual_dB": float(ri)}
                      for mi, Li, fi, ri in zip(m, L, fit, resid)],
        "local_rates": local,
        "exponential_all_points": exp_all,
        "quadratic_m2to7": {"c2": float(q[0]), "c1": float(q[1]),
                            "c0": float(q[2]), "note": "diagnostic only"},
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("fit: level = %.3f %+.3f m dB  (m=2..6, R2=%.6f)" %
          (intercept, slope, r2), flush=True)
    for row in out["residuals"]:
        print("  m=%2d actual %8.3f fit %8.3f resid %+6.3f" %
              (row["m"], row["actual_dB"], row["fit_dB"],
               row["residual_dB"]), flush=True)

    # ---- new Fig. 1 ------------------------------------------------------
    Rg0 = R_ghost(K0)
    a_tuned = E40["baselines"]["ghost_alpha_tuned"]["alpha"]
    Rg = R_ghost(a_tuned)
    sp = E40["baselines"]["single_pole_schur"]
    r_sp = sp["rho"] * np.exp(1j * np.deg2rad(sp["phi_deg"]))

    def R_single(r):
        def f(kd):
            z = np.exp(1j * np.asarray(kd))
            return np.abs((z - r) / (1.0 - r * z))
        return f

    m0 = E40["baselines"]["ghost_alpha_k0"]["maxR_dB"] * 0 + 10 ** (
        E40["baselines"]["ghost_alpha_k0"]["maxR_dB"] / 20)
    mg = 10 ** (E40["baselines"]["ghost_alpha_tuned"]["maxR_dB"] / 20)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.1))
    ax1.semilogy(m, R, "o-", ms=4.5, color="C0", lw=1.2, label="CAB design")
    ax1.semilogy(m[m <= 7], 10 ** (fit[m <= 7] / 20), "--", color="0.25",
                 lw=1.0,
                 label=r"dB fit $6.5-13.6m$ ($m=2$--$7$)")
    ax1.axhline(m0, color="0.45", ls=":", lw=1.0,
                label=r"ghost, $\alpha=k_0$")
    ax1.axhline(mg, color="C3", ls="-.", lw=1.1,
                label=r"ghost, $\alpha=0.204k_0$")
    ax1.axhline(10 ** (sp["maxR_dB"] / 20), color="C2", ls=":", lw=1.2,
                label="single pole, Schur")
    ax1.set_xlabel("recurrence order $m$", fontsize=9.5)
    ax1.set_ylabel(r"band maximum $\max|R|$", fontsize=9.5)
    ax1.set_xlim(1.8, 10.2)
    ax1.set_ylim(1e-6, 3)
    ax1.tick_params(labelsize=8.4)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.set_title("(a) band maximum and one-coefficient baselines", fontsize=9.0)

    ax2.semilogy(TH, Rg0(KD), ":", color="0.45", lw=1.1,
                 label=r"ghost, $\alpha=k_0$")
    ax2.semilogy(TH, Rg(KD), "-.", color="C3", lw=1.2,
                 label=r"ghost, $\alpha=0.204k_0$")
    ax2.semilogy(TH, R_single(r_sp)(KD), ":", color="C2", lw=1.4,
                 label="single pole, Schur")
    for mm, col in ((2, "C4"), (4, "C0"), (6, "C1")):
        ax2.semilogy(TH, relation_reflection(CAB[mm], KD), "-", color=col,
                     lw=1.3, label=f"CAB $m={mm}$")
    ax2.set_xlabel(r"elevation $\theta$ (deg)", fontsize=9.5)
    ax2.set_ylabel(r"$|R(\theta)|$", fontsize=9.5)
    ax2.set_xlim(5, 30)
    ax2.set_ylim(1e-5, 2)
    ax2.tick_params(labelsize=8.4)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.set_title("(b) reflection over the design band", fontsize=9.0)

    # one shared legend below both panels (larger fonts, no data under it)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    handles = [h1[0], h1[4], h1[1], h2[3], h1[2], h2[4], h1[3], h2[5]]
    labels = [l1[0], l1[4], l1[1], l2[3], l1[2], l2[4], l1[3], l2[5]]
    fig.legend(handles, labels, loc="lower center", ncol=4,
               fontsize=7.0, frameon=False, bbox_to_anchor=(0.5, 0.005),
               columnspacing=1.1, handlelength=1.8, handletextpad=0.5,
               labelspacing=0.35)
    fig.subplots_adjust(left=0.088, right=0.985, top=0.93, bottom=0.34,
                        wspace=0.27)
    fig.savefig(os.path.join(FIG, "exp52_order_fit.png"), dpi=220,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp52_order_fit.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and exp52_order_fit.pdf", flush=True)


if __name__ == "__main__":
    main()
