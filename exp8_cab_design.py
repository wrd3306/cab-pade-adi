# -*- coding: utf-8 -*-
"""exp8 -- root-parameterised design of the compact absorbing boundary (CAB).

Boundary relation (applied at the top of every Cayley z sweep):

    psi_{N+1} + c_1 psi_N + ... + c_m psi_{N+1-m} = 0 ,
    P(lambda) = lambda^m + c_1 lambda^{m-1} + ... + c_m = prod_j (lambda - r_j) .

Design target
-------------
For a unit-circle mode ``lambda = exp(i k_z dz)`` the reflection of the
relation is

    R_rel(lambda) = |P(lambda)/P(lambda^-1)|
                  = prod_j |lambda - r_j| / |1 - r_j lambda| ,

the complex Higdon product.  This is the quantity the march realises: the
boundary row is the interior Pade operator with the ghost eliminated by the
relation, and the extrapolation defect is ``-gamma lambda^{N+1-m}P(lambda)``
(see exp10); the marched (two-pole) reflection measured in exp9 equals
``R_rel`` to a few percent at every angle, so the two-pole composite is *not*
``R_rel^2`` or ``2 R_rel``.  The per-pole target is therefore the right one.

Parameterisation: roots ``r_j = rho_j exp(i phi_j)`` with ``rho_j <= 1-delta``
so every own mode of the relation decays towards the boundary.  The optimiser
minimises a p-norm of ``R_rel`` over a dense grid in [5,30] deg (dz=0.05 m,
f=1 GHz), then the max is evaluated on a finer grid.  ``R(0)=1`` is structural.
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import (relation_reflection, relation_reflection_roots,
                        coeffs_from_roots)

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DELTA = 1e-3
BAND = (5.0, 30.0)
ANG = np.array([0, 5, 10, 15, 20, 25, 30, 45, 60], dtype=float)


def kd(theta_deg):
    return K0 * np.sin(np.deg2rad(theta_deg)) * DZ


def design(m, band=BAND, nstart=16, p=32.0, seed=7, rho_max=1.0 - DELTA):
    rng = np.random.default_rng(seed)
    th = np.linspace(band[0], band[1], 401)
    k = kd(th)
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
    return c, float(np.max(best.x[:m]))


def main():
    t0 = time.time()
    rows = []
    for m in (2, 3, 4, 5, 6):
        c, rho = design(m)
        # max on a grid 5x finer than the design grid
        th_f = np.linspace(BAND[0], BAND[1], 2001)
        rf = relation_reflection(c, kd(th_f))
        j = int(np.argmax(rf))
        R_at = {f"{t:.0f}": float(relation_reflection(c, kd(t))) for t in ANG}
        roots = np.roots(np.r_[1.0, c])
        # cross-check: |P/Q| vs product form
        xchk = float(np.max(np.abs(relation_reflection(c, kd(th_f))
                                   - relation_reflection_roots(c, kd(th_f)))))
        row = {"m": int(m), "band": list(BAND), "dz": DZ, "f_Hz": 1e9,
               "maxR": float(rf[j]), "maxR_dB": float(20 * np.log10(rf[j])),
               "theta_at_max_deg": float(th_f[j]),
               "maxrho": rho,
               "c_re": [float(v.real) for v in c],
               "c_im": [float(v.imag) for v in c],
               "roots_re": [float(v.real) for v in roots],
               "roots_im": [float(v.imag) for v in roots],
               "abs_roots": [float(abs(v)) for v in roots],
               "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
               "R_at_deg": R_at,
               "P_vs_product_maxdiff": xchk}
        rows.append(row)
        print(f"m={m}: maxR={row['maxR_dB']:7.2f} dB at {row['theta_at_max_deg']:.1f} deg"
              f"  max|root|={rho:.5f}  "
              f"R(5)={R_at['5']:.2e} R(15)={R_at['15']:.2e} R(30)={R_at['30']:.2e}"
              f"  |P/Q|-prod={xchk:.1e}  [{time.time()-t0:.0f}s]")
        print(f"     roots |.|={np.round(np.abs(roots),5)}"
              f" arg={np.round(np.degrees(np.angle(roots)),2)}")

    # ---- conservative variant: roots confined to |r| <= 0.98 -----------------
    sens_rows = []
    for m in (3, 4, 5, 6):
        c, rho = design(m, rho_max=0.98)
        th_f = np.linspace(BAND[0], BAND[1], 2001)
        rf = relation_reflection(c, kd(th_f))
        sens_rows.append({"m": int(m), "rho_max": 0.98, "maxrho": rho,
                          "maxR": float(rf.max()),
                          "maxR_dB": float(20 * np.log10(rf.max())),
                          "c_re": [float(v.real) for v in c],
                          "c_im": [float(v.imag) for v in c]})
        print(f"  radius<=0.98 m={m}: maxR={20*np.log10(rf.max()):7.2f} dB"
              f"  max|root|={rho:.4f}")

    with open(os.path.join(DAT, "cab_design.json"), "w") as f:
        json.dump({"design": rows, "radius_sensitivity": sens_rows,
                   "delta": DELTA, "band_deg": list(BAND),
                   "k0": K0, "dz": DZ,
                   "note": ("R_target = |P(z)/P(1/z)| = prod |z-r_j|/|1-r_j z|, "
                            "z=exp(i k0 sin(theta) dz). Verified against the march "
                            "in exp9_cab_audit.json.")}, f, indent=1)
    print("wrote data/cab_design.json")


if __name__ == "__main__":
    main()
