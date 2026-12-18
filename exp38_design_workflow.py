# -*- coding: utf-8 -*-
"""exp38 -- practical CAB design workflow: transfer rule, fallback minimax, I/O.

The workflow implemented here is the one described in the new "Practical
design workflow for CAB" subsection:

  inputs: frequency f, vertical step dz, target elevation band [theta1,theta2],
          order m;
  1. nu = k0 dz, k0 = 2 pi f / c;
  2. the reference design lives at nu0 = 1.0472 (1 GHz, dz = 0.05 m), band
     5-30 deg, m=4 (or m=6), roots r_j = (1-delta) exp(i beta_j nu0);
  3. if the target band equals the reference band and 0.2 <= nu/nu0 <= 2,
     transfer the roots by arg r_j = beta_j nu and rebuild the coefficients
     from p(lambda) = prod (lambda - r_j);
  4. otherwise run a new minimax at the target nu and band;
  5. check theta1 > 0 (R(0)=1 is structural), warn if theta1 = 0 or if the
     scaled arguments exceed pi/2, and re-evaluate the band maximum.

The script also runs the exact minimax at each target for comparison, so the
transfer error is measured, and records a complete input/output example and
the design wall time.  Output: data/exp38_design_workflow.json.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection, coeffs_from_roots

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp38_design_workflow.json")
C_LIGHT = 3e8
DZ_REF = 0.05
F_REF = 1e9
NU0 = 2 * np.pi * F_REF / C_LIGHT * DZ_REF
DELTA = 1e-3
BAND_REF = (5.0, 30.0)


def band_kd(nu, band, n=2001):
    th = np.linspace(band[0], band[1], n)
    return nu * np.sin(np.deg2rad(th))


def minimax(m, nu, band, delta=DELTA, nstart=16, seed=7, p=32.0):
    rng = np.random.default_rng(seed)
    rho_max = 1.0 - delta
    kd = band_kd(nu, band, 401)
    best = None
    t0 = time.time()
    for _ in range(nstart):
        phi0 = np.radians(np.sort(rng.uniform(max(1.0, band[0] - 2.0),
                                               min(34.0, band[1] + 4.0), m)))
        rho0 = rng.uniform(0.85, rho_max, m)
        x0 = np.r_[rho0, phi0]
        bnds = [(0.0, rho_max)] * m + [(-np.pi, np.pi)] * m

        def cost(x):
            c = coeffs_from_roots(x[:m], x[m:])
            r = relation_reflection(c, kd)
            return float(np.mean(r ** p) ** (1.0 / p))
        res = minimize(cost, x0, method="SLSQP", bounds=bnds,
                       options={"maxiter": 800, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    c = coeffs_from_roots(best.x[:m], best.x[m:])
    return c, time.time() - t0


def roots_from_coeffs(c):
    return np.roots(np.r_[1.0, c])


def transfer(ref_roots, nu, delta=DELTA):
    """Scale the root arguments by nu/nu0; keep the radius at 1-delta."""
    alpha = nu / NU0
    r = (1.0 - delta) * np.exp(1j * alpha * np.angle(ref_roots))
    c = np.poly(r)[1:]
    return np.asarray(c, dtype=complex), alpha


def load_reference(m):
    des = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
    r = next(v for v in des if v["m"] == m)
    c = np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
    return c


def run_case(name, f_GHz, dz, band, m=4, note=""):
    k0 = 2 * np.pi * f_GHz * 1e9 / C_LIGHT
    nu = k0 * dz
    alpha = nu / NU0
    ref = load_reference(m)
    rr = roots_from_coeffs(ref)
    same_band = (abs(band[0] - BAND_REF[0]) < 1e-12
                 and abs(band[1] - BAND_REF[1]) < 1e-12)
    # transfer level is recorded even when the workflow falls back, so the
    # stated validity range of the root-angle rule can be checked
    c_tr, _ = transfer(rr, nu)
    rf_tr = relation_reflection(c_tr, band_kd(nu, band))
    t0 = time.time()
    if same_band and 0.2 <= alpha <= 2.0:
        c, alpha = transfer(rr, nu)
        method = "root transfer"
        wall = time.time() - t0
    else:
        c, wall = minimax(m, nu, band)
        method = "new minimax"
    rf = relation_reflection(c, band_kd(nu, band))
    warnings = []
    if band[0] <= 0:
        warnings.append("theta1 = 0: R(0)=1 for every one-sided row; use theta1 > 0")
    if method == "root transfer" and np.max(np.abs(np.angle(roots_from_coeffs(c)))) > np.pi / 2:
        warnings.append("a scaled root argument exceeds 90 deg; check the root-angle rule")
    if not same_band:
        warnings.append("band differs from the reference 5-30 deg: a new minimax is required")
    elif alpha > 2.0:
        warnings.append("nu/nu0 > 2: outside the stated transfer validity range; "
                        "a new minimax was run")
    # exact minimax at the target for comparison (also gives a built-in fallback)
    c_ex, wall_ex = minimax(m, nu, band)
    rf_ex = relation_reflection(c_ex, band_kd(nu, band))
    roots = roots_from_coeffs(c)
    rec = {
        "name": name, "note": note, "f_GHz": f_GHz, "dz_m": dz,
        "nu": float(nu), "nu_over_nu0": float(alpha), "band_deg": list(band),
        "m": m, "method": method, "wall_s": float(wall),
        "warnings": warnings,
        "coeffs_re": [float(v.real) for v in c],
        "coeffs_im": [float(v.imag) for v in c],
        "root_abs": [float(abs(r)) for r in roots],
        "root_arg_deg": [float(np.degrees(np.angle(r))) for r in roots],
        "band_max_dB": float(20 * np.log10(rf.max())),
        "transfer_band_max_dB": float(20 * np.log10(rf_tr.max())),
        "band_max_exact_minimax_dB": float(20 * np.log10(rf_ex.max())),
        "transfer_error_dB": float(20 * np.log10(rf.max()) - 20 * np.log10(rf_ex.max())),
        "R_at_5": float(relation_reflection(c, nu * np.sin(np.deg2rad(5.0)))),
        "exact_wall_s": float(wall_ex),
        "exact_coeffs_re": [float(v.real) for v in c_ex],
        "exact_coeffs_im": [float(v.imag) for v in c_ex],
    }
    # validity check of the reflection law against the product form
    th = np.linspace(band[0], band[1], 101)
    kd = band_kd(nu, band, 101)
    r1 = relation_reflection(c, kd)
    z = np.exp(1j * kd)
    r2 = np.ones_like(z, dtype=float)
    for rj in roots:
        r2 *= np.abs(z - rj) / np.abs(1.0 - rj * z)
    rec["P_vs_product_maxdiff"] = float(np.max(np.abs(r1 - r2)))
    return rec


def main():
    t00 = time.time()
    cases = [
        run_case("transfer_0p9GHz_dz0p04", 0.9, 0.04, (5.0, 30.0), 4,
                 "same band, nu/nu0=0.72: root transfer"),
        run_case("transfer_1p0GHz_dz0p20", 1.0, 0.20, (5.0, 30.0), 4,
                 "same band, nu/nu0=4.0: edge of the transfer range"),
        run_case("transfer_1p0GHz_dz0p10_m6", 1.0, 0.10, (5.0, 30.0), 6,
                 "m=6, nu/nu0=2.0"),
        run_case("new_band_2p5_30", 1.0, 0.05, (2.5, 30.0), 4,
                 "different band: new minimax at the target nu"),
        run_case("new_band_1_30", 1.0, 0.05, (1.0, 30.0), 4,
                 "different band: new minimax at the target nu"),
        run_case("warning_theta1_zero", 1.0, 0.05, (0.0, 30.0), 4,
                 "theta1=0 warning example"),
    ]
    out = {"config": {
        "nu0": NU0, "reference": "1 GHz, dz=0.05 m, band 5-30 deg, delta=1e-3",
        "workflow": ["nu = k0 dz", "check band and 0.2 <= nu/nu0 <= 2",
                     "transfer roots or run minimax", "rebuild coefficients",
                     "check theta1>0 and root arguments", "evaluate band max"],
        "note": ("The transfer uses arg r_j = beta_j nu with beta_j from the "
                 "reference design; the radius stays 1-delta.  The exact "
                 "minimax at the target is run only for comparison and as the "
                 "fallback."),
    }, "cases": cases, "wall_s": {"total": time.time() - t00}}
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    for c in cases:
        print(f"{c['name']:28s} {c['method']:12s} nu/nu0={c['nu_over_nu0']:6.3f} "
              f"band={c['band_max_dB']:7.2f} dB  exact={c['band_max_exact_minimax_dB']:7.2f} dB  "
              f"warnings={c['warnings']}", flush=True)
    print("wrote", OUT, f"({time.time()-t00:.1f}s)")


if __name__ == "__main__":
    main()
