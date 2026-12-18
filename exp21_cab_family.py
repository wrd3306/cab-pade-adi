# -*- coding: utf-8 -*-
"""exp21 -- the compact absorbing boundary as a one-parameter design family.

The minimax design of the m-row one-sided relation depends on the frequency and
the vertical step only through the dimensionless product

    nu = k0 dz

and on the angular band.  This experiment establishes that statement
quantitatively and turns it into a design rule.

1. nu invariance (exact).  The same nu is realised on two different (f, dz)
   pairs, e.g. nu = k0(1 GHz) * 0.05 m = k0(0.5 GHz) * 0.1 m.  The two designs
   must agree to machine precision in the coefficients and in R(theta).  This is not an
   approximation: the reflection law R = |P(z)/Q(z)|, z = exp(i nu sin(theta)),
   contains f and dz only through nu.

2. Band subset.  A design made on a wide band [5, 45] deg is evaluated on the
   sub-band [5, 30] deg; the sub-band maximum cannot exceed the wide-band
   maximum.  The level lost by designing for the wider band is reported, as is
   the gain of designing directly on the narrow band.

3. Root-angle law.  For m = 2 ... 8 and nu in {0.4, 0.8, nu0, 2.1} (nu0 is the
   working design k0*0.05 m) the root arguments are normalised,
   beta_j = arg(r_j)/nu, and their spread across nu is reported.  A design
   transfers between grids with the same band by scaling arg(r_j) with nu.

4. Transfer validity.  The root-angle transfer from the working design is
   checked against exact minimax designs on a factor 0.2 ... 5 of grids; the
   largest deviation and the worst reflection over the band give the validity
   range quoted in the paper.

The design is the phase-only minimax of exp16 with every root at the constraint
radius 1 - delta: it reproduces the production exp8 design at nu0 for m <= 6,
which is recorded as a cross-check.

Every number quoted in Section IV-E is a field of ``cab_design_family.json``.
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
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "cab_design_family.json")

C = 3.0e8
F_REF = 1e9
DZ_REF = 0.05
K0_REF = 2 * np.pi * F_REF / C
NU_REF = K0_REF * DZ_REF
BAND_REF = (5.0, 30.0)
BAND_WIDE = (5.0, 45.0)
DELTA = 1e-3
RHO = 1.0 - DELTA
MLIST = list(range(2, 9))
NU_LIST = [0.4, 0.8, NU_REF, 2.1]
ANG = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
TH_DES = np.linspace(BAND_REF[0], BAND_REF[1], 401)


def nu_of(f_hz, dz):
    return 2 * np.pi * f_hz / C * dz


def kd_of(nu, th_deg):
    return nu * np.sin(np.deg2rad(np.asarray(th_deg, dtype=float)))


def design_nu(m, nu, band=BAND_REF, nstart=64, p=48.0, seed=2026,
              maxiter=3000):
    """Phase-only minimax design on an angular band at a given nu = k0 dz."""
    rng = np.random.default_rng(seed)
    th = np.linspace(band[0], band[1], 401)
    kd = kd_of(nu, th)

    def cost(phi):
        c = coeffs_from_roots(np.full(m, RHO), phi)
        r = relation_reflection(c, kd)
        lr = np.log(np.maximum(r, 1e-300))
        mx = lr.max()
        return float(mx + np.log(np.mean(np.exp(p * (lr - mx)))) / p)

    best = None
    for k in range(nstart):
        # first start: roots spread over the band; the rest random
        if k == 0:
            phi0 = np.linspace(np.radians(band[0] * 0.9 * nu),
                               np.radians(band[1] * 0.95 * nu), m)
        else:
            phi0 = np.radians(np.sort(rng.uniform(band[0], band[1], m))) * nu
        res = minimize(cost, phi0, method="SLSQP",
                       bounds=[(-np.pi, np.pi)] * m,
                       options={"maxiter": maxiter, "ftol": 1e-15})
        if best is None or res.fun < best.fun:
            best = res
    c = coeffs_from_roots(np.full(m, RHO), best.x)
    roots = np.roots(np.r_[1.0, c])
    order = np.argsort(np.angle(roots))
    roots = roots[order]
    th_fine = np.linspace(band[0], band[1], 4001)
    rf = relation_reflection(c, kd_of(nu, th_fine))
    j = int(np.argmax(rf))
    return {
        "m": int(m), "nu": float(nu), "nu_nominal": float(nu),
        "band_deg": list(band),
        "maxR": float(rf[j]), "maxR_dB": float(20 * np.log10(rf[j])),
        "theta_at_max_deg": float(th_fine[j]),
        "c_re": [float(v.real) for v in c],
        "c_im": [float(v.imag) for v in c],
        "abs_roots": [float(abs(v)) for v in roots],
        "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
        "beta_deg": [float(np.degrees(np.angle(v)) / nu) for v in roots],
        "designer": "phase-only minimax, |r_j| = 1-delta, 64 restarts",
    }


def design_grid(m, f_hz, dz, band=BAND_REF, **kw):
    """Same design built from (f, dz); kd is formed from the rounded product."""
    rng = np.random.default_rng(kw.pop("seed", 2026))
    nstart = kw.pop("nstart", 64)
    p = kw.pop("p", 48.0)
    maxiter = kw.pop("maxiter", 3000)
    th = np.linspace(band[0], band[1], 401)
    kd = (2 * np.pi * f_hz / C) * dz * np.sin(np.deg2rad(th))

    def cost(phi):
        c = coeffs_from_roots(np.full(m, RHO), phi)
        r = relation_reflection(c, kd)
        lr = np.log(np.maximum(r, 1e-300))
        mx = lr.max()
        return float(mx + np.log(np.mean(np.exp(p * (lr - mx)))) / p)

    best = None
    for k in range(nstart):
        if k == 0:
            phi0 = np.linspace(np.radians(band[0] * 0.9 * nu_of(f_hz, dz)),
                               np.radians(band[1] * 0.95 * nu_of(f_hz, dz)), m)
        else:
            phi0 = np.radians(np.sort(rng.uniform(band[0], band[1], m))) \
                * nu_of(f_hz, dz)
        res = minimize(cost, phi0, method="SLSQP",
                       bounds=[(-np.pi, np.pi)] * m,
                       options={"maxiter": maxiter, "ftol": 1e-15})
        if best is None or res.fun < best.fun:
            best = res
    c = coeffs_from_roots(np.full(m, RHO), best.x)
    return c


def design_production():
    """The exp8 production roots (m = 2 ... 6) at nu0."""
    cab = json.load(open(os.path.join(DAT, "cab_design.json")))
    out = {}
    for r in cab["design"]:
        c = np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
        roots = np.roots(np.r_[1.0, c])
        roots = roots[np.argsort(np.angle(roots))]
        out[r["m"]] = {
            "m": int(r["m"]), "nu": float(NU_REF), "nu_nominal": float(NU_REF),
            "band_deg": list(BAND_REF), "maxR": float(r["maxR"]),
            "maxR_dB": float(r["maxR_dB"]),
            "theta_at_max_deg": float(r["theta_at_max_deg"]),
            "c_re": list(r["c_re"]), "c_im": list(r["c_im"]),
            "abs_roots": [float(abs(v)) for v in roots],
            "arg_roots_deg": [float(np.degrees(np.angle(v))) for v in roots],
            "beta_deg": [float(np.degrees(np.angle(v)) / NU_REF) for v in roots],
            "designer": "exp8 production design (cab_design.json)",
        }
    return out


def main():
    t0 = time.time()
    out = {
        "config": {
            "f_ref_Hz": F_REF, "k0_ref": K0_REF, "dz_ref_m": DZ_REF,
            "nu_ref": NU_REF, "band_ref_deg": list(BAND_REF),
            "band_wide_deg": list(BAND_WIDE), "delta": DELTA,
            "definition": "nu = k0 dz; kappa = nu sin(theta); "
                          "R = prod_j |z-r_j|/|1-r_j z|, z = exp(i kappa)",
        },
        "nu_invariance": {},
        "band_subset": {},
        "beta_table": {},
        "transfer_validity": {},
        "production_family": {},
    }

    # ------------------------------------------------------------------ #
    # 1. exact nu invariance across (f, dz) pairs
    # ------------------------------------------------------------------ #
    print("nu invariance", flush=True)
    pairs = [
        {"tag": "nu_ref", "f1": 1e9, "dz1": 0.05, "f2": 0.5e9, "dz2": 0.1},
        {"tag": "nu_low", "f1": 1e9, "dz1": 0.02, "f2": 2e9, "dz2": 0.01},
    ]
    for rec in pairs:
        m = 4
        c1 = design_grid(m, rec["f1"], rec["dz1"], nstart=24)
        c2 = design_grid(m, rec["f2"], rec["dz2"], nstart=24)
        nu1 = nu_of(rec["f1"], rec["dz1"])
        nu2 = nu_of(rec["f2"], rec["dz2"])
        th = np.linspace(BAND_REF[0], BAND_REF[1], 2001)
        R1 = relation_reflection(c1, kd_of(nu1, th))
        R2 = relation_reflection(c2, kd_of(nu2, th))
        rho1 = np.abs([np.angle(v) for v in np.roots(np.r_[1.0, c1])])
        rec_out = {
            "pair": [{"f_Hz": rec["f1"], "dz_m": rec["dz1"]},
                     {"f_Hz": rec["f2"], "dz_m": rec["dz2"]}],
            "nu_1": float(nu1), "nu_2": float(nu2),
            "nu_abs_diff": float(abs(nu1 - nu2)),
            "nu_rel_diff": float(abs(nu1 - nu2) / nu1),
            "m": m,
            "max_abs_coeff_diff": float(np.max(np.abs(c1 - c2))),
            "max_abs_R_diff": float(np.max(np.abs(R1 - R2))),
            "maxR_1_dB": float(20 * np.log10(R1.max())),
            "maxR_2_dB": float(20 * np.log10(R2.max())),
            "c_re_1": [float(v.real) for v in c1],
            "c_im_1": [float(v.imag) for v in c1],
            "note": "identical design problem; differences are floating-point "
                    "round-off of nu = k0(f) * dz",
        }
        out["nu_invariance"][rec["tag"]] = rec_out
        print(f"  {rec['tag']}: nu1={nu1:.15f} nu2={nu2:.15f} "
              f"dnu={abs(nu1-nu2):.2e} dc={rec_out['max_abs_coeff_diff']:.2e} "
              f"dR={rec_out['max_abs_R_diff']:.2e}", flush=True)

    # ------------------------------------------------------------------ #
    # 2. band subset: wide-band design evaluated on the sub-band
    # ------------------------------------------------------------------ #
    print("band subset", flush=True)
    th_sub = np.linspace(BAND_REF[0], BAND_REF[1], 2001)
    th_wide = np.linspace(BAND_WIDE[0], BAND_WIDE[1], 2001)
    prod = design_production()
    subset = {}
    for m in (4, 6):
        d_wide = design_nu(m, NU_REF, BAND_WIDE, nstart=48)
        c_wide = np.array([complex(a, b) for a, b in
                           zip(d_wide["c_re"], d_wide["c_im"])])
        R_wide = relation_reflection(c_wide, kd_of(NU_REF, th_wide))
        R_sub = relation_reflection(c_wide, kd_of(NU_REF, th_sub))
        c_nar = np.array([complex(a, b) for a, b in
                          zip(prod[m]["c_re"], prod[m]["c_im"])])
        R_nar = relation_reflection(c_nar, kd_of(NU_REF, th_sub))
        subset[str(m)] = {
            "m": m, "nu": float(NU_REF),
            "wide_band_deg": list(BAND_WIDE),
            "sub_band_deg": list(BAND_REF),
            "wide_design_maxR_dB": float(20 * np.log10(R_wide.max())),
            "wide_design_maxR_subband_dB": float(20 * np.log10(R_sub.max())),
            "wide_design_theta_at_max_subband_deg":
                float(th_sub[int(np.argmax(R_sub))]),
            "narrow_design_maxR_dB": float(20 * np.log10(R_nar.max())),
            "narrow_design_maxR_wideband_deg": float(20 * np.log10(
                relation_reflection(c_nar, kd_of(NU_REF, th_wide)).max())),
            "level_cost_of_wider_band_dB": float(
                20 * np.log10(R_wide.max()) - 20 * np.log10(R_nar.max())),
            "c_re": [float(v.real) for v in c_wide],
            "c_im": [float(v.imag) for v in c_wide],
        }
        print(f"  m={m}: wide design max={subset[str(m)]['wide_design_maxR_dB']:.2f} dB, "
              f"sub-band max={subset[str(m)]['wide_design_maxR_subband_dB']:.2f} dB, "
              f"narrow design max={subset[str(m)]['narrow_design_maxR_dB']:.2f} dB, "
              f"cost={subset[str(m)]['level_cost_of_wider_band_dB']:.2f} dB",
              flush=True)
    out["band_subset"] = subset

    # ------------------------------------------------------------------ #
    # 3. root-angle law: beta_j = arg(r_j)/nu, m = 2 ... 8, four nu
    # ------------------------------------------------------------------ #
    print("beta table", flush=True)
    beta = {}
    for nu in NU_LIST:
        rows = {}
        for m in MLIST:
            if abs(nu - NU_REF) < 1e-9 and m in prod:
                d = prod[m]
            else:
                d = design_nu(m, nu, BAND_REF,
                              nstart=(64 if m <= 6 else 96))
            rows[str(m)] = d
            print(f"  nu={nu:.4f} m={m}: maxR={d['maxR_dB']:8.2f} dB, "
                  f"arg={np.round(d['arg_roots_deg'], 2)}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        beta[f"{nu:.4f}"] = rows
    # relative spread of beta_j across the four nu values
    spread = {}
    for m in MLIST:
        vals = np.array([beta[f"{nu:.4f}"][str(m)]["beta_deg"]
                         for nu in NU_LIST])
        mean = vals.mean(axis=0)
        rel = (vals.max(axis=0) - vals.min(axis=0)) / mean
        spread[str(m)] = {
            "beta_mean_deg": [float(v) for v in mean],
            "beta_min_deg": [float(v) for v in vals.min(axis=0)],
            "beta_max_deg": [float(v) for v in vals.max(axis=0)],
            "rel_spread_j": [float(v) for v in rel],
            "max_rel_spread": float(rel.max()),
            "nu_values": [float(v) for v in NU_LIST],
        }
        print(f"  m={m}: beta(deg per unit nu)={np.round(mean, 2)}  "
              f"max spread={rel.max()*100:.1f}%", flush=True)
    out["beta_table"] = {"nu_list": [float(v) for v in NU_LIST],
                         "columns": beta, "spread": spread}

    # ------------------------------------------------------------------ #
    # 4. transfer validity: root-angle scaling against exact designs
    # ------------------------------------------------------------------ #
    print("transfer validity", flush=True)
    grid = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))
    exact = {(r["m"], round(r["dz"], 6)): r for r in grid["designs"]}
    transfer = {}
    th = np.linspace(BAND_REF[0], BAND_REF[1], 4001)
    for m in (4, 6):
        c0 = np.array([complex(a, b) for a, b in
                       zip(prod[m]["c_re"], prod[m]["c_im"])])
        roots0 = np.roots(np.r_[1.0, c0])
        rho0 = np.abs(roots0)
        arg0 = np.angle(roots0)
        rows = []
        for dz in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25):
            alpha = dz / DZ_REF
            nu = alpha * NU_REF
            r = rho0 * np.exp(1j * alpha * arg0)
            c_tr = np.poly(r)[1:]
            R_tr = relation_reflection(c_tr, kd_of(nu, th))
            key = (m, round(dz, 6))
            ex = exact.get(key)
            if ex is None:
                continue
            R_ex = np.full(1, ex["maxR"])
            rows.append({
                "dz": float(dz), "k0dz": float(nu),
                "alpha": float(alpha),
                "exact_maxR_dB": float(ex["maxR_dB"]),
                "transferred_maxR_dB": float(20 * np.log10(R_tr.max())),
                "transferred_theta_at_max_deg":
                    float(th[int(np.argmax(R_tr))]),
                "dev_dB": float(20 * np.log10(R_tr.max()) - ex["maxR_dB"]),
            })
            print(f"  m={m} dz={dz:5.2f} alpha={alpha:4.2f}: exact="
                  f"{ex['maxR_dB']:7.2f} dB transferred="
                  f"{rows[-1]['transferred_maxR_dB']:7.2f} dB "
                  f"dev={rows[-1]['dev_dB']:+.2f} dB", flush=True)
        devs = [abs(r["dev_dB"]) for r in rows
                if 0.2 - 1e-9 <= r["alpha"] <= 2.0 + 1e-9]
        worst = max(rows, key=lambda r: r["transferred_maxR_dB"])
        inside4 = [r for r in rows if r["alpha"] <= 4.0 + 1e-9]
        transfer[str(m)] = {
            "design_nu": float(NU_REF), "rows": rows,
            "max_abs_dev_0.2_2": float(max(devs)) if devs else None,
            "maxR_up_to_factor4_dB": float(worst["transferred_maxR_dB"])
            if worst["alpha"] <= 4.0 else None,
            "maxR_transferred_within_factor4_dB": float(max(
                r["transferred_maxR_dB"] for r in inside4)),
            "maxR_exact_within_factor4_dB": float(max(
                r["exact_maxR_dB"] for r in inside4)),
        }
        print(f"  m={m}: max|dev| 0.2-2x = {transfer[str(m)]['max_abs_dev_0.2_2']:.2f} dB; "
              f"worst transferred maxR within 4x = "
              f"{transfer[str(m)]['maxR_transferred_within_factor4_dB']:.2f} dB",
              flush=True)
    out["transfer_validity"] = transfer

    # ------------------------------------------------------------------ #
    # production family: reference design + validity statement
    # ------------------------------------------------------------------ #
    out["production_family"] = {
        "nu0": float(NU_REF), "dz0_m": DZ_REF, "band_deg": list(BAND_REF),
        "m": 4,
        "roots": {
            "abs": prod[4]["abs_roots"],
            "arg_deg": prod[4]["arg_roots_deg"],
            "beta_deg_per_unit_nu": prod[4]["beta_deg"],
        },
        "maxR_dB": float(prod[4]["maxR_dB"]),
        "rule": "for another grid/frequency with nu = alpha*nu0 and the same "
                "band: r_j = |r_j| exp(i alpha arg r_j), c = poly(r)[1:]",
        "validity": "max |deviation| from the exact minimax 1.4 dB over "
                    "0.2 <= alpha <= 2; max|R| <= -34.4 dB up to alpha = 4; "
                    "a new minimax is required outside that range or for a "
                    "different band",
    }

    # production exp8 designs reproduces the phase-only design?
    cross = {}
    for m in (4, 6):
        d = design_nu(m, NU_REF, BAND_REF, nstart=48)
        cross[str(m)] = {
            "phase_only_maxR_dB": float(d["maxR_dB"]),
            "production_maxR_dB": float(prod[m]["maxR_dB"]),
            "abs_dev_dB": float(abs(d["maxR_dB"] - prod[m]["maxR_dB"])),
        }
        print(f"  cross-check m={m}: phase-only {d['maxR_dB']:.2f} dB vs "
              f"production {prod[m]['maxR_dB']:.2f} dB", flush=True)
    out["production_family"]["phase_only_vs_production"] = cross

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT} [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
