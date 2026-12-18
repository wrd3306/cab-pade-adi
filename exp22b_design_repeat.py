# -*- coding: utf-8 -*-
"""exp22b -- production-settings repeatability and spectrum-weighted m = 6.

Companion to exp22.  exp22 used a p-continuation for all its designs; the
coefficients of Table I were produced p = 32 and 16 random
starts (exp8_cab_design.py).  This script therefore repeats the *production*
design of Table I from three seeds at the production settings, and computes
the spectrum-weighted designs for m = 4 and m = 6 on the same grid so that
the paper can state the beam-averaged design level for both working
orders.

Output: ``data/exp22b_design_repeat.json``.
"""
import os
import sys
import json
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection, coeffs_from_roots

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp22b_design_repeat.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
NU = K0 * DZ
WAIST = 10.0
DELTA = 1e-3
BAND = (5.0, 30.0)
TH_GRID = np.linspace(0.0, 35.0, 7001)
KD_GRID = NU * np.sin(np.deg2rad(TH_GRID))
KZ_GRID = K0 * np.sin(np.deg2rad(TH_GRID))
TH0 = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
TH0_DES = np.linspace(5.0, 30.0, 101)
_KZ0_DES = K0 * np.sin(np.deg2rad(TH0_DES))
W_DES = np.exp(-(KZ_GRID[None, :] - _KZ0_DES[:, None]) ** 2 * WAIST ** 2 / 2.0)
W_DES_SUM = W_DES.sum(axis=1)


def kd(theta_deg):
    return NU * np.sin(np.deg2rad(theta_deg))


def beam_average_vec(c, th0, waist=WAIST):
    kz0 = K0 * np.sin(np.deg2rad(np.asarray(th0, float)))
    wgt = np.exp(-(KZ_GRID[None, :] - kz0[:, None]) ** 2 * waist ** 2 / 2.0)
    R = relation_reflection(c, KD_GRID)
    return np.sqrt((wgt @ R ** 2) / wgt.sum(axis=1))


def design(m, nstart=16, seed=7, p=32.0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(nstart):
        x = np.r_[rng.uniform(0.85, 1 - DELTA, m),
                  np.radians(np.sort(rng.uniform(3.0, 34.0, m)))]
        bnds = [(0.0, 1 - DELTA)] * m + [(-np.pi, np.pi)] * m

        def cost(xx):
            c = coeffs_from_roots(xx[:m], xx[m:])
            th = np.linspace(BAND[0], BAND[1], 401)
            return float(np.mean(relation_reflection(c, kd(th)) ** p) ** (1 / p))

        res = minimize(cost, x, method="SLSQP", bounds=bnds,
                       options={"maxiter": 800, "ftol": 1e-12})
        c = coeffs_from_roots(res.x[:m], res.x[m:])
        f = float(np.max(relation_reflection(c, kd(
            np.linspace(BAND[0], BAND[1], 2001)))))
        if best is None or f < best[0]:
            best = (f, c)
    return best[1], best[0]


def design_beam(m, th0d, nstart=8, seed=7, p_cont=(16.0, 32.0, 64.0)):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(nstart):
        x = np.r_[rng.uniform(0.85, 1 - DELTA, m),
                  np.radians(np.sort(rng.uniform(3.0, 34.0, m)))]
        bnds = [(0.0, 1 - DELTA)] * m + [(-np.pi, np.pi)] * m
        for p in p_cont:
            def cost(xx, p=p):
                c = coeffs_from_roots(xx[:m], xx[m:])
                R = relation_reflection(c, KD_GRID)
                rb = np.sqrt((W_DES @ R ** 2) / W_DES_SUM)
                return float(np.mean(rb ** p) ** (1 / p))
            res = minimize(cost, x, method="SLSQP", bounds=bnds,
                           options={"maxiter": 400, "ftol": 1e-12})
            if np.isfinite(res.fun):
                x = res.x
        c = coeffs_from_roots(x[:m], x[m:])
        R = relation_reflection(c, KD_GRID)
        f = float(np.sqrt(np.max((W_DES @ R ** 2) / W_DES_SUM)))
        if best is None or f < best[0]:
            best = (f, c)
    return best[1], best[0]


def summarise(c):
    thf = np.linspace(5, 30, 2001)
    R = relation_reflection(c, kd(thf))
    j = int(np.argmax(R))
    rb = beam_average_vec(c, TH0)
    rr = relation_reflection(c, kd(TH0))
    return {"band_max_5_30_dB": float(20 * np.log10(R.max())),
            "argmax_deg": float(thf[j]),
            "beam_avg": {f"{t:g}": float(v) for t, v in zip(TH0, rb)},
            "beam_avg_dB": {f"{t:g}": float(20 * np.log10(v))
                            for t, v in zip(TH0, rb)},
            "R_dB": {f"{t:g}": float(20 * np.log10(max(v, 1e-30)))
                     for t, v in zip(TH0, rr)}}


def main():
    t00 = time.time()
    out = {"config": {"nu": NU, "dz": DZ, "waist_m": WAIST,
                      "delta": DELTA, "band_deg": list(BAND),
                      "production": "p = 32, nstart = 16, SLSQP ftol 1e-12",
                      "spectrum": "p-continuation 8,16,32,64; objective = "
                                  "max over beam centres of sqrt(<R^2>)"},
           "production_seeds": {}, "spectrum_weighted": {}}

    print("== production settings (p=32, 16 starts), three seeds ==", flush=True)
    for seed in (7, 17, 27):
        c, f = design(4, seed=seed)
        s = summarise(c)
        out["production_seeds"][str(seed)] = {
            "maxR_dB": float(20 * np.log10(f)),
            "c_re": [float(v.real) for v in c],
            "c_im": [float(v.imag) for v in c],
            "summary": s}
        print(f"  seed {seed:2d}: max|R|={20*np.log10(f):.4f} dB, "
              f"beam-avg(5deg)={s['beam_avg_dB']['5']:.2f} dB", flush=True)
    se = list(out["production_seeds"].values())
    lv = [v["maxR_dB"] for v in se]
    dmax = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            ci = np.array([complex(a, b) for a, b in
                           zip(se[i]["c_re"], se[i]["c_im"])])
            cj = np.array([complex(a, b) for a, b in
                           zip(se[j]["c_re"], se[j]["c_im"])])
            dmax = max(dmax, float(np.max(np.abs(ci - cj))))
    out["production_repeatability"] = {
        "level_spread_dB": float(max(lv) - min(lv)),
        "max_abs_coeff_diff": dmax,
        "maxR_dB_values": [float(v) for v in lv]}
    print(f"  spread {max(lv)-min(lv):.5f} dB, max|dc|={dmax:.2e}", flush=True)

    print("== spectrum-weighted design ==", flush=True)
    th0d = np.linspace(5.0, 30.0, 101)
    for m in (4, 6):
        c, f = design_beam(m, th0d)
        s = summarise(c)
        s["design_max_beam_avg_dB"] = float(20 * np.log10(f))
        s["c_re"] = [float(v.real) for v in c]
        s["c_im"] = [float(v.imag) for v in c]
        out["spectrum_weighted"][str(m)] = s
        print(f"  m={m}: band max {s['band_max_5_30_dB']:.2f} dB, "
              f"beam-avg max {s['design_max_beam_avg_dB']:.2f} dB", flush=True)
        print("    beam-avg dB: " + "  ".join(
            f"{k}deg {v:.2f}" for k, v in s["beam_avg_dB"].items()), flush=True)
        print("    R_rel   dB: " + "  ".join(
            f"{k}deg {v:.2f}" for k, v in s["R_dB"].items()), flush=True)

    out["wall_s_total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
