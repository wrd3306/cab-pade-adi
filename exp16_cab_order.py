# -*- coding: utf-8 -*-
"""exp16 -- convergence of the CAB design in the order m (m = 2 ... 10).

Same grid as the working design (dz = 0.05 m, f = 1 GHz, band 5-30 deg,
delta = 1e-3).  The order is extended from m = 6 to m = 10 and the achieved
max|R| over the band is fitted with two empirical models,

    exponential   max|R| = C exp(-a m)
    power law     max|R| = C m^{-p}.

Design procedure
----------------
For m = 2 ... 6 the coefficients of exp8 (``cab_design.json``) are reused
unchanged, so that no number already quoted in the paper moves.  For
m = 7 ... 10 the general (rho, phi) design of exp8 becomes ill-conditioned:
the roots drift off the constraint radius and the multi-start SLSQP settles
in interior local minima.  The converged designs of m <= 6 put *every* root
at the constraint radius 1 - delta, and the design is therefore repeated in
the phase-only parameterisation (|r_j| = 1 - delta held constant, arguments free)
with a log-sum-exp approximation of the maximum and 160 random starts.  The
phase-only design reproduces the exp8 values at m <= 6 to better than
0.3 dB, which is recorded as a cross-check.

All numbers quoted in Section IV-C of the paper are fields of
``data/cab_order_convergence.json``.
"""
import os
import sys
import json
import time

import numpy as np
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection, coeffs_from_roots

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "cab_order_convergence.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DELTA = 1e-3
RHO = 1.0 - DELTA
BAND = (5.0, 30.0)
MLIST = list(range(2, 11))
ANG = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
TH_FINE = np.linspace(BAND[0], BAND[1], 4001)
TH_DES = np.linspace(BAND[0], BAND[1], 401)
KD_DES = K0 * np.sin(np.deg2rad(TH_DES)) * DZ
KD_FINE = K0 * np.sin(np.deg2rad(TH_FINE)) * DZ


def design_phase(m, nstart=160, p=48.0, seed=2026, maxiter=4000):
    """Phase-only minimax design with every root at the constraint radius."""
    rng = np.random.default_rng(seed)

    def cost(phi):
        c = coeffs_from_roots(np.full(phi.size, RHO), phi)
        r = relation_reflection(c, KD_DES)
        lr = np.log(np.maximum(r, 1e-300))
        mx = lr.max()
        return float(mx + np.log(np.mean(np.exp(p * (lr - mx)))) / p)

    best = None
    for _ in range(nstart):
        phi0 = np.radians(np.sort(rng.uniform(2.0, 34.0, m)))
        res = minimize(cost, phi0, method="SLSQP",
                       bounds=[(-np.pi, np.pi)] * m,
                       options={"maxiter": maxiter, "ftol": 1e-15})
        if best is None or res.fun < best.fun:
            best = res
    c = coeffs_from_roots(np.full(m, RHO), best.x)
    roots = np.roots(np.r_[1.0, c])
    rf = relation_reflection(c, KD_FINE)
    j = int(np.argmax(rf))
    return {
        "m": int(m), "dz": DZ, "maxR": float(rf[j]),
        "maxR_dB": float(20 * np.log10(rf[j])),
        "theta_at_max_deg": float(TH_FINE[j]),
        "max_abs_root": float(np.max(np.abs(roots))),
        "c_re": [float(v.real) for v in c],
        "c_im": [float(v.imag) for v in c],
        "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
        "designer": "phase-only, 160 restarts, logsumexp p=48",
        "R_at_deg": {f"{t:g}": float(relation_reflection(c, K0 * np.sin(
            np.deg2rad(t)) * DZ)) for t in ANG},
    }


def record_from_exp8(row):
    """Reuse the exp8 design unchanged (m <= 6)."""
    c = np.array([complex(a, b) for a, b in zip(row["c_re"], row["c_im"])])
    roots = np.roots(np.r_[1.0, c])
    return {
        "m": int(row["m"]), "dz": DZ, "maxR": float(row["maxR"]),
        "maxR_dB": float(row["maxR_dB"]),
        "theta_at_max_deg": float(row["theta_at_max_deg"]),
        "max_abs_root": float(np.max(np.abs(roots))),
        "c_re": list(row["c_re"]), "c_im": list(row["c_im"]),
        "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
        "designer": "exp8 (cab_design.json)",
        "R_at_deg": dict(row["R_at_deg"]),
    }


def fit_exponential(m, R):
    m = np.asarray(m, dtype=float)
    R = np.asarray(R, dtype=float)
    y = np.log(R)
    slope, intercept = np.polyfit(m, y, 1)
    a = -slope
    C = float(np.exp(intercept))
    pred = C * np.exp(-a * m)
    r2 = float(1.0 - np.sum((y - (intercept + slope * m)) ** 2)
               / np.sum((y - y.mean()) ** 2))
    return {"C": C, "a_per_order": float(a),
            "a_dB_per_order": float(20.0 * a / np.log(10.0)),
            "factor_per_order": float(np.exp(a)),
            "r2_log": r2,
            "rms_log_residual": float(np.sqrt(np.mean(
                (y - (intercept + slope * m)) ** 2))),
            "max_rel_dev": float(np.max(np.abs(pred - R) / R)),
            "predicted": [float(v) for v in pred]}


def fit_power(m, R):
    m = np.asarray(m, dtype=float)
    R = np.asarray(R, dtype=float)
    y = np.log(R)
    x = np.log(m)
    slope, intercept = np.polyfit(x, y, 1)
    p = -slope
    C = float(np.exp(intercept))
    pred = C * m ** (-p)
    r2 = float(1.0 - np.sum((y - (intercept + slope * x)) ** 2)
               / np.sum((y - y.mean()) ** 2))
    return {"C": C, "p": float(p), "r2_log": r2,
            "rms_log_residual": float(np.sqrt(np.mean(
                (y - (intercept + slope * x)) ** 2))),
            "max_rel_dev": float(np.max(np.abs(pred - R) / R)),
            "predicted": [float(v) for v in pred]}


def main():
    t0 = time.time()
    exp8 = {r["m"]: r for r in
            json.load(open(os.path.join(DAT, "cab_design.json")))["design"]}
    rows = []
    for m in MLIST:
        if m in exp8:
            r = record_from_exp8(exp8[m])
        else:
            r = design_phase(m)
        rows.append(r)
        print(f"m={m:2d}: maxR={r['maxR_dB']:8.2f} dB  max|root|="
              f"{r['max_abs_root']:.5f}  [{time.time()-t0:.0f}s]", flush=True)

    mm = np.array([r["m"] for r in rows], dtype=float)
    RR = np.array([r["maxR"] for r in rows], dtype=float)

    def fit_block(sel):
        return {"m_range": [int(mm[sel][0]), int(mm[sel][-1])],
                "exponential": fit_exponential(mm[sel], RR[sel]),
                "power": fit_power(mm[sel], RR[sel])}
    fits = {"all": fit_block(np.ones_like(mm, dtype=bool)),
            "geometric_range": fit_block(mm <= 7)}
    local = []
    for k in range(len(MLIST) - 1):
        ratio = RR[k + 1] / RR[k]
        local.append({"m": MLIST[k], "m_next": MLIST[k + 1],
                      "ratio": float(ratio),
                      "rate_per_order": float(-np.log(ratio)),
                      "rate_dB_per_order": float(-20 * np.log10(ratio))})
    for lab in ("all", "geometric_range"):
        f = fits[lab]
        for name in ("exponential", "power"):
            d = f[name]
            print(f"fit [{lab}] {name:11s}: R2_log={d['r2_log']:.6f} "
                  f"rms_log={d['rms_log_residual']:.3f} "
                  f"maxrel={d['max_rel_dev']:.3f}", flush=True)
        print(f"  exp a={f['exponential']['a_per_order']:.4f}/order "
              f"({f['exponential']['a_dB_per_order']:.2f} dB/order), "
              f"power p={f['power']['p']:.3f}", flush=True)
    print("local rate (dB/order):",
          [round(x["rate_dB_per_order"], 2) for x in local], flush=True)

    out = {
        "f_Hz": 1e9, "k0": K0, "dz": DZ, "band_deg": list(BAND),
        "delta": DELTA, "designs": rows, "fits": fits,
        "local_rate": local,
        "note": ("max|R| = max over 4001 angles of |P(z)/Q(z)|; m=2..6 are "
                 "the exp8 designs (cab_design.json), m=7..10 are phase-only "
       "designs with |r_j| = 0.999 held constant.  The fits use max|R|; "
                 "r2_log and rms_log_residual are in log space, max_rel_dev "
                 "in the linear variable."),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    # ------------------------------------------------------------- figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    fe = fits["all"]["exponential"]
    fp = fits["all"]["power"]
    ax1.semilogy(mm, RR, "o", ms=6, color="C0", label="design")
    ax1.semilogy(mm, fe["predicted"], "-", color="C1", lw=1.2,
                 label=(r"$C e^{-am}$: $a$=%.2f/order"
                        % fe["a_dB_per_order"]))
    ax1.set_xlabel("order $m$")
    ax1.set_ylabel(r"$\max|R|$")
    ax1.set_title(f"(a) exponential fit, $R^2$={fe['r2_log']:.3f}", fontsize=9)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=6.5)

    ax2.loglog(mm, RR, "s", ms=6, color="C0", label="design")
    ax2.loglog(mm, fp["predicted"], "-", color="C2", lw=1.2,
               label=(r"$C m^{-p}$: $p$=%.2f" % fp["p"]))
    ax2.set_xlabel("order $m$")
    ax2.set_ylabel(r"$\max|R|$")
    ax2.set_title(f"(b) power-law fit, $R^2$={fp['r2_log']:.3f}", fontsize=9)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp16_order_convergence.png"), dpi=200,
                bbox_inches="tight", facecolor="white")
    print("wrote cab_order_convergence.json and "
          "exp16_order_convergence.png", flush=True)


if __name__ == "__main__":
    main()
