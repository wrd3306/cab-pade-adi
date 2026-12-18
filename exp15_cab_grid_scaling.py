# -*- coding: utf-8 -*-
"""exp15 -- grid scaling of the compact absorbing boundary (CAB) design.

Question: the CAB coefficients of exp8 are designed for one grid
(dz = 0.05 m, 1 GHz, band 5-30 deg).  What happens when the vertical grid
changes, and can one design be transferred between grids?

The design problem for a plane wave of elevation theta is a function of the
single dimensionless variable kappa = k0 dz sin(theta): the exact reflection
of the one-sided relation is R = |P(z)/Q(z)| with z = exp(i kappa), i.e.

    R = prod_j |z - r_j| / |1 - r_j z| ,

and for |z| = 1 this equals prod_j |z - r_j| / |z - conj(r_j)|.  Hence the
design depends on the grid only through the dimensionless band
kappa in [k0 dz sin 5 deg, k0 dz sin 30 deg].

Three things are computed.

(a) The root-parameterised minimax design is repeated for
    dz = 0.01, 0.02, 0.05, 0.1, 0.2, 0.25 m with the same physical band
    (5-30 deg) and f = 1 GHz, for m = 4 and m = 6.  Coefficients, roots and
    the achieved max|R| over the band are recorded.

(b) The scaling hypothesis c_j(dz) = A_j (k0 dz)^{p_j} is tested with a
    log-log fit of the real and imaginary parts (and of the modulus) of every
    coefficient, reporting R^2 and the maximum relative deviation.  It is
    then compared with the alternative that the optimal roots keep the
    constraint radius and have arguments proportional to k0 dz,
    arg r_j = beta_j k0 dz.

(c) Cross-grid reuse: the exact reflection R = |P/Q| produced by the
    coefficients designed at dz_i is evaluated on the grid dz_j for every
    pair.  Three reuse modes are compared: direct reuse of the coefficients,
    power-law reuse c_j(dz) = c_j(dz_0) (dz/dz_0)^j, and root-angle reuse,
    r_j(dz) = |r_j(dz_0)| exp(i (dz/dz_0) arg r_j(dz_0)).

All numbers quoted in Section IV-E of the paper are fields of
``data/cab_grid_scaling.json``.  The dz = 0.25 m design is also the
one used by the three-dimensional range-dependent duct of exp17.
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
OUT = os.path.join(DAT, "cab_grid_scaling.json")

K0 = 2 * np.pi * 1e9 / 3e8
BAND = (5.0, 30.0)
DELTA = 1e-3
DZS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25]
DZS_FIT = [0.01, 0.02, 0.05]          # narrow-band subset
MLIST = [4, 6]
ANG = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
TH_FINE = np.linspace(BAND[0], BAND[1], 2001)


def kd(theta_deg, dz):
    return K0 * np.sin(np.deg2rad(theta_deg)) * dz


def design(m, dz, nstart=16, p=32.0, seed=7, rho_max=1.0 - DELTA):
    """Root-parameterised minimax design, identical algorithm to exp8."""
    rng = np.random.default_rng(seed)
    th = np.linspace(BAND[0], BAND[1], 401)
    k = kd(th, dz)
    best = None
    for _ in range(nstart):
        phi0 = np.radians(np.sort(rng.uniform(3.0, 34.0, m)))
        rho0 = rng.uniform(0.85, rho_max, m)
        x0 = np.r_[rho0, phi0]
        bnds = [(0.0, rho_max)] * m + [(-np.pi, np.pi)] * m

        def cost(x):
            c = coeffs_from_roots(x[:m], x[m:])
            r = relation_reflection(c, k)
            return float(np.mean(r ** p) ** (1.0 / p))

        res = minimize(cost, x0, method="SLSQP", bounds=bnds,
                       options={"maxiter": 800, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    c = coeffs_from_roots(best.x[:m], best.x[m:])
    rf = relation_reflection(c, kd(TH_FINE, dz))
    jmax = int(np.argmax(rf))
    roots = np.roots(np.r_[1.0, c])
    return {
        "m": int(m), "dz": float(dz), "k0dz": float(K0 * dz),
        "band_deg": list(BAND), "delta": DELTA,
        "maxR": float(rf[jmax]), "maxR_dB": float(20 * np.log10(rf[jmax])),
        "theta_at_max_deg": float(TH_FINE[jmax]),
        "max_abs_root": float(np.max(np.abs(roots))),
        "c_re": [float(v.real) for v in c],
        "c_im": [float(v.imag) for v in c],
        "abs_roots": [float(abs(v)) for v in roots],
        "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
        "R_at_deg": {f"{t:g}": float(relation_reflection(c, kd(t, dz)))
                     for t in ANG},
    }


def maxR_over_band(c, dz):
    r = relation_reflection(c, kd(TH_FINE, dz))
    j = int(np.argmax(r))
    return float(r[j]), float(TH_FINE[j])


def fit_power_law(t, v):
    """Fit v = A t^p on a log-log regression; v may carry a constant sign."""
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    nz = np.abs(v) > 1e-300
    sign = np.sign(v[nz])
    sign_consistent = bool(np.all(sign == sign[0]))
    lv = np.log(np.abs(v[nz]))
    lt = np.log(t[nz])
    p, lnA = np.polyfit(lt, lv, 1)
    pred_mag = np.exp(lnA) * t ** p
    if sign_consistent:
        A = float(sign[0] * np.exp(lnA))
        pred = sign[0] * pred_mag
        maxrel = float(np.max(np.abs(pred - v) / np.abs(v)))
    else:
        A = float("nan")
        maxrel = float("nan")
    ss_res = float(np.sum((lv - (lnA + p * lt)) ** 2))
    ss_tot = float(np.sum((lv - np.mean(lv)) ** 2))
    return {
        "A": A, "p": float(p),
        "r2_log": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "max_rel_dev": maxrel, "sign_consistent": sign_consistent,
    }


def analyse_power_law(rows, m, dzs):
    t = np.array([K0 * dz for dz in dzs])
    sel = [r for r in rows if r["m"] == m and r["dz"] in dzs]
    comps = []
    for j in range(m):
        comp = {"j": j + 1}
        for name, vals in (
                ("real", [r["c_re"][j] for r in sel]),
                ("imag", [r["c_im"][j] for r in sel]),
                ("modulus", [np.hypot(r["c_re"][j], r["c_im"][j])
                             for r in sel])):
            comp[name] = fit_power_law(t, vals)
        comps.append(comp)
    devs = [c[part]["max_rel_dev"] for c in comps
            for part in ("real", "imag")]
    finite = [d for d in devs if np.isfinite(d)]
    n_signchange = int(sum(1 for c in comps for part in ("real", "imag")
                           if not c[part]["sign_consistent"]))
    return {
        "dz_subset": list(dzs),
        "components": comps,
        "n_components": 2 * m,
        "n_sign_change": n_signchange,
        "max_rel_dev_all": float(max(finite)) if finite else float("nan"),
        "mean_rel_dev_all": float(np.mean(finite)) if finite else float("nan"),
    }


def root_args_sorted(row):
    c = np.array([complex(a, b) for a, b in zip(row["c_re"], row["c_im"])])
    return np.sort(np.angle(np.roots(np.r_[1.0, c])))


def analyse_root_scaling(rows, m):
    """arg r_j = beta_j k0 dz for the grids before the arc wraps past pi/2."""
    sel = [r for r in rows if r["m"] == m and r["dz"] <= 0.1]
    betas = np.zeros((len(sel), m))
    k0dz = np.array([K0 * r["dz"] for r in sel])
    for i, r in enumerate(sel):
        betas[i] = root_args_sorted(r) / k0dz[i]
    beta = betas.mean(axis=0)
    rel = np.abs(betas / beta[None, :] - 1.0)
    return {
        "dz_used": [r["dz"] for r in sel],
        "beta_j": [float(b) for b in beta],
        "beta_j_deg_per_k0dz": [float(np.degrees(b)) for b in beta],
        "max_rel_dev_beta": float(rel.max()),
    }


def roots_r(c):
    roots = np.roots(np.r_[1.0, c])
    return np.abs(roots), np.angle(roots)


def scaled_by_root_angle(c0, alpha):
    """Scale root arguments by alpha, keeping the root radii."""
    rho, arg = roots_r(c0)
    return np.poly(rho * np.exp(1j * alpha * arg))[1:]


def main():
    t0 = time.time()
    cab = json.load(open(os.path.join(DAT, "cab_design.json")))
    ref = {(r["m"], r["dz"]): r for r in cab["design"]}

    rows = []
    for m in MLIST:
        for dz in DZS:
            r = design(m, dz)
            if (m, dz) in ref:
                old = ref[(m, dz)]
                r["reproduces_exp8"] = {
                    "maxR_dB": float(old["maxR_dB"]),
                    "dc_max": float(max(abs(a - b) for a, b in
                                        zip(r["c_re"] + r["c_im"],
                                            old["c_re"] + old["c_im"]))),
                }
            rows.append(r)
            print(f"m={m} dz={dz:5.2f} k0dz={K0*dz:5.3f}: "
                  f"maxR={r['maxR_dB']:7.2f} dB at "
                  f"{r['theta_at_max_deg']:.1f} deg"
                  f"  max|root|={r['max_abs_root']:.5f}"
                  f"  [{time.time()-t0:.0f}s]", flush=True)

    # ------------------------------------------------- power-law hypothesis
    power_law = {str(m): analyse_power_law(rows, m, DZS) for m in MLIST}
    power_law_narrow = {str(m): analyse_power_law(rows, m, DZS_FIT)
                        for m in MLIST}
    for lab, pw in (("all grids", power_law),
                    ("dz<=0.05", power_law_narrow)):
        for m in MLIST:
            d = pw[str(m)]
            print(f"power law [{lab}] m={m}: max rel dev "
                  f"{d['max_rel_dev_all']:.3f}, mean {d['mean_rel_dev_all']:.3f}"
                  f", sign changes {d['n_sign_change']}/{d['n_components']}")
    for m in MLIST:
        for c in power_law[str(m)]["components"]:
            print(f"  m={m} c{c['j']}: |c| p={c['modulus']['p']:+.3f} "
                  f"R2={c['modulus']['r2_log']:.3f} | "
                  f"Re p={c['real']['p']:+.3f} dev={c['real']['max_rel_dev']:.3f}"
                  f" | Im p={c['imag']['p']:+.3f} "
                  f"dev={c['imag']['max_rel_dev']:.3f}")

    root_scaling = {str(m): analyse_root_scaling(rows, m) for m in MLIST}
    for m in MLIST:
        rs = root_scaling[str(m)]
        print(f"root-angle law m={m}: beta(deg per k0dz)="
              f"{np.round(rs['beta_j_deg_per_k0dz'], 3)}"
              f"  max rel dev={rs['max_rel_dev_beta']:.4f}")

    # ------------------------------------------------------- cross-grid reuse
    design_of = {(r["m"], r["dz"]): np.array(
        [complex(a, b) for a, b in zip(r["c_re"], r["c_im"])]) for r in rows}

    cross = {}
    for m in MLIST:
        direct = np.zeros((len(DZS), len(DZS)))
        scaled = np.zeros((len(DZS), len(DZS)))
        power = np.zeros((len(DZS), len(DZS)))
        ang = {}
        for i, dz_d in enumerate(DZS):
            c0 = design_of[(m, dz_d)]
            for j, dz_e in enumerate(DZS):
                direct[i, j], _ = maxR_over_band(c0, dz_e)
                scaled[i, j], _ = maxR_over_band(
                    scaled_by_root_angle(c0, dz_e / dz_d), dz_e)
                pcoef = np.array([c0[k] * (dz_e / dz_d) ** (k + 1)
                                  for k in range(m)])
                power[i, j], _ = maxR_over_band(pcoef, dz_e)
                ang[f"{dz_d:g}->{dz_e:g}"] = {
                    f"{t:g}": float(relation_reflection(c0, kd(t, dz_e)))
                    for t in ANG}
        cross[str(m)] = {
            "dz_design": list(DZS), "dz_eval": list(DZS),
            "maxR_direct_dB": (20 * np.log10(direct)).tolist(),
            "maxR_root_angle_dB": (20 * np.log10(scaled)).tolist(),
            "maxR_power_law_dB": (20 * np.log10(power)).tolist(),
            "R_at_deg_direct": ang,
        }

    # transfer from the working grid dz0 = 0.05 m
    dz0 = 0.05
    transfer = {}
    for m in MLIST:
        c0 = design_of[(m, dz0)]
        tab = []
        for dz in DZS:
            ez, th_e = maxR_over_band(design_of[(m, dz)], dz)
            di, th_d = maxR_over_band(c0, dz)
            rs, th_r = maxR_over_band(scaled_by_root_angle(c0, dz / dz0), dz)
            pcoef = np.array([c0[k] * (dz / dz0) ** (k + 1)
                              for k in range(m)])
            pw, th_p = maxR_over_band(pcoef, dz)
            tab.append({
                "dz": float(dz), "k0dz": float(K0 * dz),
                "exact_maxR_dB": float(20 * np.log10(ez)),
                "direct_maxR_dB": float(20 * np.log10(di)),
                "direct_theta_deg": th_d,
                "direct_dev_dB": float(20 * np.log10(di / ez)),
                "root_angle_maxR_dB": float(20 * np.log10(rs)),
                "root_angle_theta_deg": th_r,
                "root_angle_dev_dB": float(20 * np.log10(rs / ez)),
                "power_law_maxR_dB": float(20 * np.log10(pw)),
                "power_law_theta_deg": th_p,
            })
        transfer[str(m)] = {"design_dz": dz0, "rows": tab}

    ratio_dev = {}
    for m in MLIST:
        rows_m = transfer[str(m)]["rows"]
        devs = [abs(r["root_angle_dev_dB"]) for r in rows_m
                if 0.2 - 1e-9 <= r["dz"] / dz0 <= 2.0 + 1e-9]
        ratio_dev[str(m)] = {
            "ratio_range": [0.2, 2.0],
            "max_abs_root_angle_dev_dB": float(max(devs)),
            "root_angle_maxR_below_minus34dB_up_to_ratio": float(max(
                round(r["dz"] / dz0, 6) for r in rows_m
                if r["root_angle_maxR_dB"] <= -34.0)),
        }

    def below30(m, key):
        return sorted({r["dz"] / dz0 for r in transfer[str(m)]["rows"]
                       if r[key] <= -30.0})
    rules = {str(m): {
        "dz0": dz0,
        "root_angle_ratio_below_minus30": below30(m, "root_angle_maxR_dB"),
        "direct_ratio_below_minus30": below30(m, "direct_maxR_dB"),
        "power_law_ratio_below_minus30": below30(m, "power_law_maxR_dB"),
    } for m in MLIST}

    out = {
        "f_Hz": 1e9, "k0": K0, "band_deg": list(BAND), "delta": DELTA,
        "designs": rows,
        "power_law": power_law,
        "power_law_narrow_band": power_law_narrow,
        "root_angle_law": root_scaling,
        "cross_grid": cross,
        "transfer_from_dz005": transfer,
        "reuse_rule": rules,
        "transfer_error": ratio_dev,
        "note": ("R = |P(z)/Q(z)|, z = exp(i k0 sin(theta) dz).  'direct' "
                 "reuse applies the dz=0.05 coefficients unchanged; "
                 "'power_law' multiplies c_j by (dz/0.05)^j; 'root_angle' "
                 "scales arg r_j by dz/0.05 and keeps |r_j|."),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    # ------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax1, ax2, ax3 = axs
    tgrid = np.array([K0 * dz for dz in DZS])
    mk = ["o", "s", "^", "D"]
    for j in range(4):
        angs = []
        for r in rows:
            if r["m"] == 4:
                a = np.degrees(root_args_sorted(r))
                if r["dz"] <= 0.1:
                    angs.append(a[j])
                else:
                    angs.append(np.nan)
        ax1.plot(tgrid, angs, mk[j] + "-", ms=4.5, lw=1.0,
                 label=f"$r_{{{j+1}}}$")
    beta = root_scaling["4"]["beta_j_deg_per_k0dz"]
    tt = np.linspace(tgrid[0], tgrid[3], 50)
    for j in range(4):
        ax1.plot(tt, beta[j] * tt, "k:", lw=0.8)
    ax1.set_xlabel(r"$k_0\Delta z$")
    ax1.set_ylabel(r"$\arg r_j$ (deg)")
    ax1.set_title("(a) root arguments scale with $k_0\\Delta z$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=6, ncol=2)

    def heat(ax, mat, title):
        im = ax.imshow(mat, cmap="viridis_r", vmin=-60, vmax=0,
                       origin="lower", aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                        fontsize=5.0,
                        color="white" if mat[i, j] < -30 else "black")
        ax.set_xticks(range(len(DZS)))
        ax.set_yticks(range(len(DZS)))
        ax.set_xticklabels([f"{d:g}" for d in DZS], fontsize=6)
        ax.set_yticklabels([f"{d:g}" for d in DZS], fontsize=6)
        ax.set_xlabel(r"evaluation $\Delta z$ (m)", fontsize=7)
        ax.set_ylabel(r"design $\Delta z$ (m)", fontsize=7)
        ax.set_title(title, fontsize=9)
        return im
    heat(ax2, np.array(cross["4"]["maxR_direct_dB"]),
         "(b) direct reuse, $\\max|R|$ (dB)")
    im = heat(ax3, np.array(cross["4"]["maxR_root_angle_dB"]),
              "(c) root-angle reuse, $\\max|R|$ (dB)")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp15_grid_scaling.png"), dpi=200,
                bbox_inches="tight", facecolor="white")
    print("wrote cab_grid_scaling.json and exp15_grid_scaling.png", flush=True)


if __name__ == "__main__":
    main()
