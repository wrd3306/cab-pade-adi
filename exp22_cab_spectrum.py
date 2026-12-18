# -*- coding: utf-8 -*-
"""exp22 -- spectrum-averaged (beam-averaged) design metrics of the CAB.

Motivation
----------
exp9 measured the reflection of a 10 m-waist beam, whose vertical wavenumber
spectrum is Gaussian with ``sigma_theta ~ 1/(k0 w) = 0.27 deg``.  The
*pointwise* minimax level (-48.0 dB at 5 deg) is not what a 5 deg beam sees:
the beam average is ``sqrt(<R^2>) = 5.7e-3`` (-44.8 dB) at 5 deg, because
half of the beam power sits below the lower band edge where ``R`` rises
steeply.

This experiment
  1. evaluates the exact reflection ``R_rel(theta)`` of the working designs on
     the full band 0-30 deg and records the band maximum over 5-30 deg, the
     argmax, the comb structure (nulls), and the values below the band edge;
  2. evaluates the beam-averaged reflection
     ``Rb(theta0) = sqrt( sum R^2 exp(-(kz-kz0)^2 w^2/2) / sum w )``
     (the same power weighting as ``exp9.predict_R``) on 5-30 deg, and a
     Gaussian-in-angle variant used to quote the design definition;
  3. re-designs the row for the *beam-averaged* objective (spectrum-weighted
     minimax) and for a band widened 2.5 deg below the lowest working
     elevation, so the design level refers to what a beam sees;
  4. repeatability: the m = 4 design from three independent seeds, and the
     multi-start statistics/failure rate of the m = 8--10 designs.

All numbers go to ``data/exp22_cab_spectrum.json``."""
import os
import sys
import json
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import (relation_reflection, coeffs_from_roots)

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
NU = K0 * DZ
WAIST = 10.0                    # beam waist of the exp9 measurement [m]
DELTA = 1e-3
BAND = (5.0, 30.0)
SIGMA_TH = float(np.rad2deg(1.0 / (K0 * WAIST)))   # 0.274 deg
OUT = os.path.join(DAT, "exp22_cab_spectrum.json")


def kd(theta_deg):
    return K0 * np.sin(np.deg2rad(theta_deg)) * DZ


# ---------------------------------------------------------------------------
# beam-average machinery
# ---------------------------------------------------------------------------
TH_GRID = np.linspace(0.0, 35.0, 7001)
KD_GRID = kd(TH_GRID)
KZ_GRID = KD_GRID / DZ


def beam_average(c, theta0_deg, waist=WAIST):
    """sqrt(<R^2>) with the exp9 power weighting in vertical wavenumber."""
    kz0 = K0 * np.sin(np.deg2rad(theta0_deg))
    wgt = np.exp(-(KZ_GRID - kz0) ** 2 * waist ** 2 / 2.0)
    R = relation_reflection(c, KD_GRID)
    return float(np.sqrt(np.sum(R ** 2 * wgt) / np.sum(wgt)))


def beam_average_angle(c, theta0_deg, sigma_deg=SIGMA_TH):
    """sqrt(<R^2>) with a power spectrum Gaussian in elevation angle."""
    wgt = np.exp(-(TH_GRID - theta0_deg) ** 2 / (2.0 * sigma_deg ** 2))
    R = relation_reflection(c, KD_GRID)
    return float(np.sqrt(np.sum(R ** 2 * wgt) / np.sum(wgt)))


def beam_average_vec(c, theta0_deg, waist=WAIST):
    """Vectorised over beam centres (exp9 weighting, vectorised over kz)."""
    kz0 = K0 * np.sin(np.deg2rad(np.asarray(theta0_deg, float)))
    wgt = np.exp(-(KZ_GRID[None, :] - kz0[:, None]) ** 2 * waist ** 2 / 2.0)
    R = relation_reflection(c, KD_GRID)
    return np.sqrt((wgt @ (R ** 2)) / wgt.sum(axis=1))


TH0 = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------
def _cost_band(x, m, band_deg, p):
    c = coeffs_from_roots(x[:m], x[m:])
    th = np.linspace(band_deg[0], band_deg[1], 401)
    r = relation_reflection(c, kd(th))
    return float(np.mean(r ** p) ** (1.0 / p))


def _cost_beam(x, m, th0, p):
    c = coeffs_from_roots(x[:m], x[m:])
    rb = beam_average_vec(c, th0)
    return float(np.mean(rb ** p) ** (1.0 / p))


def design(m, band=BAND, nstart=16, seed=7, rho_max=1.0 - DELTA,
           kind="band", th0=None, p_cont=(8.0, 16.0, 32.0, 64.0)):
    """Multi-start SLSQP design; returns the best of ``nstart`` starts."""
    rng = np.random.default_rng(seed)
    best_x, best_f = None, np.inf
    finals = []
    t0 = time.time()
    for _ in range(nstart):
        phi0 = np.radians(np.sort(rng.uniform(3.0, 34.0, m)))
        rho0 = rng.uniform(0.85, rho_max, m)
        x = np.r_[rho0, phi0]
        bnds = [(0.0, rho_max)] * m + [(-np.pi, np.pi)] * m
        for p in p_cont:                      # p-continuation
            if kind == "band":
                fun = lambda xx, p=p: _cost_band(xx, m, band, p)
            else:
                fun = lambda xx, p=p: _cost_beam(xx, m, th0, p)
            res = minimize(fun, x, method="SLSQP", bounds=bnds,
                           options={"maxiter": 400, "ftol": 1e-12})
            if np.isfinite(res.fun):
                x = res.x
        c = coeffs_from_roots(x[:m], x[m:])
        if kind == "band":
            thf = np.linspace(band[0], band[1], 2001)
            f = float(np.max(relation_reflection(c, kd(thf))))
        else:
            f = float(np.max(beam_average_vec(c, th0)))
        finals.append(f)
        if f < best_f:
            best_f, best_x = f, x
    c = coeffs_from_roots(best_x[:m], best_x[m:])
    return c, float(np.max(best_x[:m])), np.asarray(finals), time.time() - t0


def summarise(c, band=BAND):
    th = np.linspace(0.0, 30.0, 30001)
    R = relation_reflection(c, kd(th))
    bandm = R[(th >= band[0]) & (th <= band[1])]
    thb = th[(th >= band[0]) & (th <= band[1])]
    j = int(np.argmax(bandm))
    loc = np.where((R[1:-1] < R[:-2]) & (R[1:-1] < R[2:]) & (R[1:-1] < 1e-3))[0] + 1
    rr = relation_reflection(c, kd(TH0))
    return {
        "band_max_between_edges": float(bandm[j]),
        "argmax_deg": float(thb[j]),
        "R_at_deg": {f"{t:g}": float(v) for t, v in zip(TH0, rr)},
        "beam_avg_wavenumber": {f"{t:g}": beam_average(c, t) for t in TH0},
        "beam_avg_angle": {f"{t:g}": beam_average_angle(c, t) for t in TH0},
        "nulls_deg_dB": [[float(th[i]), float(20 * np.log10(max(R[i], 1e-30)))]
                         for i in loc],
        "below_band_R": {f"{a:g}": float(relation_reflection(c, kd(a)))
                         for a in (0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 4.73, 4.9)},
        "above_band_R": {f"{a:g}": float(relation_reflection(c, kd(a)))
                         for a in (30.5, 31.0, 32.0, 35.0)},
        "R_0deg": float(relation_reflection(c, kd(0.0))),
    }


def main():
    t00 = time.time()
    DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
    C = {r["m"]: np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
         for r in DES}
    AUD = json.load(open(os.path.join(DAT, "exp9_cab_audit.json")))
    MEAS = {int(k[3:]): dict(zip(
                [f"{t:g}" for t in AUD["angle_sweep"][k]["theta"]],
                AUD["angle_sweep"][k]["R_meas"]))
            for k in ("cab4", "cab6")}

    out = {"config": {"k0": K0, "dz": DZ, "nu": NU, "waist_m": WAIST,
                      "delta": DELTA, "band_deg": list(BAND),
                      "sigma_theta_deg": SIGMA_TH},
           "note": ("R_rel(theta) = |p(z)/p(1/z)|, z = exp(i k0 sin(theta) dz); "
                    "beam average sqrt(<R^2>) with the exp9 power weighting "
                    "exp(-(kz-kz0)^2 w^2/2), w = 10 m, i.e. Gaussian in "
                    "elevation with sigma_theta = 1/(k0 w) = 0.274 deg; "
                    "measured R from exp9"),
           "working_design": {}, "spectrum_design": {}, "widened_band": {},
           "repeatability": {}, "multistart_failures": {}, "comparison": {}}

    # ---- working designs ------------------------------------------------
    for m in (4, 6):
        s = summarise(C[m])
        s["beam_avg_exp9_R_pred"] = dict(zip(
            [f"{t:g}" for t in AUD["angle_sweep"][f"cab{m}"]["theta"]],
            AUD["angle_sweep"][f"cab{m}"]["R_pred"]))
        s["measured_R"] = MEAS[m]
        s["measured_over_beam_avg"] = {
            k: float(MEAS[m][k] / s["beam_avg_wavenumber"][k]) for k in MEAS[m]}
        s["nominal_over_beam_avg"] = {
            k: float(s["R_at_deg"][k] / s["beam_avg_wavenumber"][k])
            for k in s["R_at_deg"]}
        out["working_design"][str(m)] = s
        print(f"\nm={m}: band max (5-30) "
              f"{20*np.log10(s['band_max_between_edges']):.2f} dB at "
              f"{s['argmax_deg']:.2f} deg, R(0)={s['R_0deg']:.6f}")
        print("  theta:      " + "".join(f"{t:8g}" for t in TH0))
        print("  R_rel dB:   " + "".join(
            f"{20*np.log10(max(s['R_at_deg'][f'{t:g}'],1e-30)):8.2f}" for t in TH0))
        print("  beamavg dB: " + "".join(
            f"{20*np.log10(s['beam_avg_wavenumber'][f'{t:g}']):8.2f}" for t in TH0))
        print("  beamavg_ang:" + "".join(
            f"{20*np.log10(s['beam_avg_angle'][f'{t:g}']):8.2f}" for t in TH0))
        print("  meas/beamavg:" + "".join(
            f"{s['measured_over_beam_avg'][k]:8.4f}" for k in MEAS[m]))
        print("  nominal/beamavg:" + "".join(
            f"{s['nominal_over_beam_avg'][k]:8.3f}" for k in s["nominal_over_beam_avg"]))
        print("  below-band R: " + "  ".join(
            f"{k}deg {20*np.log10(max(v,1e-30)):.1f}dB"
            for k, v in s["below_band_R"].items()))
        print("  nulls: " + "  ".join(f"{a:.2f}deg {b:.1f}dB"
                                      for a, b in s["nulls_deg_dB"]))

    # ---- spectrum-weighted design ------------------------------------
    print("\n== spectrum-weighted design, m=4 ==")
    th0d = np.linspace(5.0, 30.0, 101)
    c_b, rhob, finals_b, tb = design(4, kind="beam", th0=th0d, nstart=16,
                                     seed=11)
    sb = summarise(c_b)
    sb["band_max_5_30_dB"] = float(20 * np.log10(
        np.max(relation_reflection(c_b, kd(np.linspace(5, 30, 2001))))))
    sb["design_max_beam_avg_dB"] = float(20 * np.log10(
        beam_average_vec(c_b, th0d).max()))
    sb["c_re"] = [float(v.real) for v in c_b]
    sb["c_im"] = [float(v.imag) for v in c_b]
    sb["wall_s"] = tb
    out["spectrum_design"] = sb
    print(f"  band max {sb['band_max_5_30_dB']:.2f} dB, beam-avg max "
          f"{sb['design_max_beam_avg_dB']:.2f} dB, "
          f"beam-avg(5) {20*np.log10(sb['beam_avg_wavenumber']['5']):.2f} dB")
    print("  beamavg dB: " + "".join(
        f"{20*np.log10(sb['beam_avg_wavenumber'][f'{t:g}']):8.2f}" for t in TH0))
    print("  R_rel  dB:  " + "".join(
        f"{20*np.log10(max(sb['R_at_deg'][f'{t:g}'],1e-30)):8.2f}" for t in TH0))

    # ---- widened band design 2.5-30 deg ---------------------------------
    print("\n== widened band 2.5-30 deg, m=4 ==")
    c_w, rhow, finals_w, tw = design(4, band=(2.5, 30.0), nstart=16, seed=13)
    sw = summarise(c_w, band=(2.5, 30.0))
    sw["band_max_2p5_30_dB"] = float(20 * np.log10(
        np.max(relation_reflection(c_w, kd(np.linspace(2.5, 30, 2001))))))
    sw["band_max_5_30_dB"] = float(20 * np.log10(
        np.max(relation_reflection(c_w, kd(np.linspace(5, 30, 2001))))))
    sw["c_re"] = [float(v.real) for v in c_w]
    sw["c_im"] = [float(v.imag) for v in c_w]
    sw["wall_s"] = tw
    out["widened_band"] = sw
    print(f"  band max 2.5-30 {sw['band_max_2p5_30_dB']:.2f} dB, "
          f"5-30 {sw['band_max_5_30_dB']:.2f} dB, "
          f"beam-avg(5) {20*np.log10(sw['beam_avg_wavenumber']['5']):.2f} dB")
    print("  beamavg dB: " + "".join(
        f"{20*np.log10(sw['beam_avg_wavenumber'][f'{t:g}']):8.2f}" for t in TH0))

    # ---- comparison of the three designs --------------------------------
    cmp = {}
    for tag, c in (("working_5_30", C[4]), ("spectrum_weighted", c_b),
                   ("widened_2p5_30", c_w)):
        rr = relation_reflection(c, kd(np.linspace(5, 30, 2001)))
        rb = beam_average_vec(c, TH0)
        cmp[tag] = {
            "band_max_5_30_dB": float(20 * np.log10(rr.max())),
            "beam_avg_at_5": float(rb[0]),
            "beam_avg_max_dB": float(20 * np.log10(rb.max())),
            "beam_avg_at_30": float(rb[-1]),
            "R_4p73": float(relation_reflection(c, kd(4.73))),
            "R_4deg": float(relation_reflection(c, kd(4.0))),
        }
    out["comparison"] = cmp
    print("\n== design comparison ==")
    for k, v in cmp.items():
        print(f"  {k:18s}: band max {v['band_max_5_30_dB']:7.2f} dB, "
              f"beam-avg(5) {v['beam_avg_at_5']:.3e} "
              f"({20*np.log10(v['beam_avg_at_5']):6.2f} dB), "
              f"R(4.73)={v['R_4p73']:.3e}")

    # ---- repeatability: three seeds -------------------------------------
    print("\n== repeatability, m=4, three seeds ==")
    rep = {}
    for seed in (7, 17, 27):
        c, rho, finals, wall = design(4, seed=seed, nstart=16)
        thf = np.linspace(5, 30, 2001)
        rep[str(seed)] = {
            "maxR_dB": float(20 * np.log10(relation_reflection(c, kd(thf)).max())),
            "c_re": [float(v.real) for v in c],
            "c_im": [float(v.imag) for v in c],
            "wall_s": wall}
        print(f"  seed {seed:2d}: max|R|={rep[str(seed)]['maxR_dB']:.4f} dB "
              f"({wall:.1f}s)")
    se = list(rep.values())
    lv = [v["maxR_dB"] for v in se]
    dmax = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            ci = np.array([complex(a, b) for a, b in
                           zip(se[i]["c_re"], se[i]["c_im"])])
            cj = np.array([complex(a, b) for a, b in
                           zip(se[j]["c_re"], se[j]["c_im"])])
            dmax = max(dmax, float(np.max(np.abs(ci - cj))))
    out["repeatability"] = {"seeds": rep,
                            "level_spread_dB": float(max(lv) - min(lv)),
                            "max_abs_coeff_diff": dmax}
    print(f"  level spread {max(lv)-min(lv):.4f} dB, max|dc|={dmax:.2e}")

    # ---- multi-start failure statistics for m >= 8 ----------------------
    print("\n== multi-start failure statistics, m = 8, 9, 10 ==")
    fails = {}
    for m in (8, 9, 10):
        c, rho, finals, wall = design(m, nstart=12, seed=5)
        thf = np.linspace(5, 30, 4001)
        best = float(20 * np.log10(relation_reflection(c, kd(thf)).max()))
        fdb = 20 * np.log10(np.maximum(finals, 1e-300))
        fails[str(m)] = {
            "nstart": 12, "wall_s": wall,
            "best_dB": best, "median_dB": float(np.median(fdb)),
            "worst_dB": float(fdb.max()),
            "frac_within_0p1_dB": float(np.mean(fdb <= best + 0.1)),
            "frac_within_1_dB": float(np.mean(fdb <= best + 1.0)),
            "all_start_levels_dB": [float(v) for v in fdb],
            "maxrho": rho,
            "c_re": [float(v.real) for v in c],
            "c_im": [float(v.imag) for v in c]}
        print(f"  m={m}: best {best:7.2f} dB, median "
              f"{np.median(fdb):7.2f}, worst {fdb.max():7.2f}, "
              f"within 1 dB: {np.mean(fdb <= best + 1.0)*100:.0f}% "
              f"({wall:.0f}s)")
    out["multistart_failures"] = fails

    out["wall_s_total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}  ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
