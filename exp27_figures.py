# -*- coding: utf-8 -*-
"""exp27 -- paper figures drawn from stored records.

Regenerates three figures from the JSON records:

  * ``exp16_order_convergence.png``  -- Fig. 1, band maximum versus order
    with the dB-form fit;
  * ``exp1_halfstep_phase.png``      -- Fig. 2, refraction half-step bar
    chart and wide-angle phase error;
  * ``exp22_cab_band.png``           -- Fig. 5, full 0-30 deg |R(theta)|
    with the comb structure, and the beam-averaged reflection with the
    measured points and the spectrum-weighted design.

All panels are written at 200 dpi with explicit tick locators."""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, LogLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
WAIST = 10.0
TH0 = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
TH_GRID = np.linspace(0.0, 35.0, 7001)
KD_GRID = K0 * np.sin(np.deg2rad(TH_GRID)) * DZ
KZ_GRID = K0 * np.sin(np.deg2rad(TH_GRID))


def kd(t):
    return K0 * np.sin(np.deg2rad(t)) * DZ


def beam_avg(c, th0, waist=WAIST):
    kz0 = K0 * np.sin(np.deg2rad(np.asarray(th0, float)))
    wgt = np.exp(-(KZ_GRID[None, :] - kz0[:, None]) ** 2 * waist ** 2 / 2.0)
    R = relation_reflection(c, KD_GRID)
    return np.sqrt((wgt @ R ** 2) / wgt.sum(axis=1))


def coeffs(re):
    return np.array([complex(a, b) for a, b in zip(re["c_re"], re["c_im"])])


# ============================================================ Fig. 1
def fig_order():
    d = json.load(open(os.path.join(DAT, "cab_order_convergence.json")))
    des = d["designs"]
    m = np.array([r["m"] for r in des], float)
    y = np.array([r["maxR_dB"] for r in des], float)
    fits = d["fits"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax1.plot(m, y, "o", ms=4.5, color="C0", label=r"design $\max|R|$")
    mm = np.linspace(2, 10, 200)
    fa = fits["all"]["exponential"]
    ax1.plot(mm, 20 * np.log10(fa["C"] * np.exp(-fa["a_per_order"] * mm)),
             "-", color="C1", lw=1.0,
             label=r"$%.2f\,e^{-%.2f m}$ (all $m$)" % (fa["C"], fa["a_per_order"]))
    ax1.set_xlabel("order $m$")
    ax1.set_ylabel(r"band maximum of $|R|$ (dB)")
    ax1.set_xticks(np.arange(2, 11, 1))
    ax1.set_xlim(1.6, 10.4)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=6.5, loc="upper right")
    ax1.set_title("(a) semilog", fontsize=8)

    ax2.plot(m, y, "o", ms=4.5, color="C0")
    fp = fits["all"]["power"]
    ax2.plot(mm, 20 * np.log10(fp["C"] * mm ** (-fp["p"])), "-", color="C2",
             lw=1.0, label=r"$%.1f\,m^{-%.2f}$" % (fp["C"], fp["p"]))
    ax2.set_xlabel("order $m$")
    ax2.set_ylabel(r"band maximum of $|R|$ (dB)")
    ax2.set_xticks(np.arange(2, 11, 1))
    ax2.set_xlim(1.6, 10.4)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.5, loc="upper right")
    ax2.set_title("(b) power law on linear $m$", fontsize=8)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp16_order_convergence.png")
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


# ============================================================ Fig. 2
def fig_phase():
    d = json.load(open(os.path.join(DAT, "exp1_halfstep.json")))
    pe = d["phase_error"]
    dx = np.array([0.125, 0.25, 0.5, 1.0, 2.0])
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for th, col in zip((5, 10, 15, 20, 25, 30),
                       ("C0", "C1", "C2", "C3", "C4", "C5")):
        y = np.array([pe[f"{th}.0_{x}"] for x in dx])
        ax.loglog(dx, np.abs(y), "o-", ms=3, lw=0.9, color=col,
                  label=f"{th}$^\\circ$")
    yn = np.array([d["narrow_phase_error_dx1"][f"{th}.0"]
                   for th in (5, 10, 15, 20, 25, 30)])
    ax.loglog(np.ones_like(yn), yn, "s", ms=3.5, mfc="none", color="k",
              label=r"narrow-angle, $\Delta x=1$ m")
    ax.set_xlabel(r"range step $\Delta x$ (m)")
    ax.set_ylabel("per-step phase error (rad)")
    ax.set_xlim(0.1, 12)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=5.6, ncol=2, loc="upper left")
    fig.tight_layout(pad=0.3)
    p = os.path.join(FIG, "exp1_halfstep_phase.png")
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp1_halfstep_phase.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


# ============================================================ Fig. 5
def fig_band():
    ded = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
    C4 = coeffs(next(r for r in ded if r["m"] == 4))
    C6 = coeffs(next(r for r in ded if r["m"] == 6))
    d22 = json.load(open(os.path.join(DAT, "exp22b_design_repeat.json")))
    Cs4 = coeffs(d22["spectrum_weighted"]["4"])
    Cs6 = coeffs(d22["spectrum_weighted"]["6"])
    aud = json.load(open(os.path.join(DAT, "exp9_cab_audit.json")))
    meas = np.array(aud["angle_sweep"]["cab4"]["R_meas"])
    thm = np.array(aud["angle_sweep"]["cab4"]["theta"])
    th = np.linspace(1e-3, 30, 6001)
    kdv = kd(th)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for c, lab, col, ls in ((C4, r"$m=4$, pointwise", "C0", "-"),
                            (Cs4, r"$m=4$, spectrum-weighted", "C1", "--"),
                            (C6, r"$m=6$, pointwise", "C3", ":")):
        R = relation_reflection(c, kdv)
        a1.semilogy(th, np.maximum(R, 1e-12), ls, color=col, lw=1.0, label=lab)
    a1.axvspan(5, 30, color="0.9", zorder=0)
    a1.axvline(5, color="0.35", ls="--", lw=0.8)
    a1.axvline(30, color="0.35", ls="--", lw=0.8)
    a1.axhline(10 ** (-48.0 / 20), color="0.35", ls="-.", lw=0.8)
    a1.text(18.0, 10 ** (-46.5 / 20), r"design $-48.0$ dB",
            fontsize=7.0, color="0.35")
    a1.text(5.3, 0.55, r"$5^\circ$", fontsize=7.0, color="0.35")
    a1.text(28.0, 0.55, r"$30^\circ$", fontsize=7.0, color="0.35")
    a1.set_xlim(1, 30)
    a1.set_ylim(1e-10, 1.2)
    a1.set_xlabel(r"elevation $\theta$ (deg)", fontsize=9.5)
    a1.set_ylabel(r"$|R(\theta)|$", fontsize=9.5)
    a1.set_xticks([1, 5, 10, 15, 20, 25, 30])
    a1.tick_params(labelsize=8.6)
    a1.grid(alpha=0.25, which="both")
    a1.legend(fontsize=7.0, loc="lower left", framealpha=0.95,
              borderpad=0.35, handlelength=1.6, labelspacing=0.25)
    a1.set_title("(a) full band", fontsize=9.0)

    th0 = np.linspace(3, 30, 400)
    for c, lab, col, ls in ((C4, r"$m=4$, pointwise", "C0", "-"),
                            (Cs4, r"$m=4$, spectrum-weighted", "C1", "--")):
        a2.plot(th0, 20 * np.log10(beam_avg(c, th0)), ls, color=col, lw=1.0,
                label=lab)
    a2.plot(thm, 20 * np.log10(meas), "ko", ms=4, label="measured")
    a2.axhline(-48.0, color="0.5", lw=0.8, ls="-.")
    a2.text(18.5, -45.4, r"pointwise design $-48.0$ dB", fontsize=7.0,
            color="0.35")
    a2.set_xlim(3, 30)
    a2.set_xlabel(r"beam centre $\theta_0$ (deg)", fontsize=9.5)
    a2.set_ylabel(r"$\sqrt{\langle R^2\rangle}$ (dB)", fontsize=9.5)
    a2.set_xticks([5, 10, 15, 20, 25, 30])
    a2.tick_params(labelsize=8.6)
    a2.grid(alpha=0.25)
    a2.legend(fontsize=7.0, loc="upper center", framealpha=0.95,
              borderpad=0.35, handlelength=1.6, labelspacing=0.25)
    a2.set_title("(b) beam-averaged", fontsize=9.0)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp22_cab_band.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp22_cab_band.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    fig_order()
    fig_phase()
    fig_band()
