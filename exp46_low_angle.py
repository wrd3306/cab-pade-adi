# -*- coding: utf-8 -*-
"""exp46 -- the 0-5 deg gap: low-elevation reflection of the CAB and the caps.

The design band of the paper is 5-30 deg, while the leaking flux at the top of
a tropospheric duct is concentrated below 5 deg.  This experiment supplies the
low-angle reflection numbers:

  1. pointwise |R(theta)| of the m=4 CAB at 0.5, 1, 2, 3, 4 and 5 deg for the
     three designs already used in the paper: band 5-30 (the working design),
     band 2.5-30 and band 1-30 (the fresh minimax designs of exp38).  These are
     exact evaluations of the closed-form discrete law.
  2. plane-wave reflection of the 20-, 40- and 80-row stretched caps (A = 12
     neper) at the same angles, computed as the steady-state scattering
     coefficient of the exact two-pole step operator: on the physical rows the
     field is e^{i kz z} + R e^{-i kz z}, on the cap rows it is the solution of
     B1 psi = A1 w, B2 w = lambda A2 psi with the Dirichlet top row, and
     lambda is the physical dispersion.  The calculation is validated against
     the beam measurements of exp9/exp39/exp41 at 5, 15 and 30 deg.
  3. the crossover angle below which each cap reflects less than each CAB
     design, and the practical lower limit of the method.

Output: ``data/exp46_low_angle.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import relation_reflection
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp46_low_angle.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125
NU = K0 * DZ
NZ = 2000
ANGLES = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
TH_FINE = np.linspace(0.05, 30.0, 2401)


# --------------------------------------------------------------------------
# CAB designs (m = 4): working 5-30 and the fresh minimax 2.5-30 / 1-30
# --------------------------------------------------------------------------
def load_designs():
    out = {}
    d = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
    r = next(x for x in d if x["m"] == 4)
    out["5-30"] = np.array([complex(a, b) for a, b in
                            zip(r["c_re"], r["c_im"])])
    wf = json.load(open(os.path.join(DAT, "exp38_design_workflow.json")))
    for c in wf["cases"]:
        if c["name"] == "new_band_2p5_30":
            out["2.5-30"] = np.array([complex(a, b) for a, b in
                                      zip(c["coeffs_re"], c["coeffs_im"])])
        if c["name"] == "new_band_1_30":
            out["1-30"] = np.array([complex(a, b) for a, b in
                                    zip(c["coeffs_re"], c["coeffs_im"])])
    return out


def kd(theta_deg):
    return NU * np.sin(np.deg2rad(np.asarray(theta_deg, float)))


# --------------------------------------------------------------------------
# plane-wave scattering of the implemented cap (two-pole operator)
# --------------------------------------------------------------------------
def row_coeffs(m, cL, cR):
    N = m.Nz
    s = m.s
    sh = m.s_half
    q = 1.0 / K0 ** 2
    sup = 1.0 / (s[:-1] * sh[:-1] * DZ ** 2) * q
    sub = 1.0 / (s[1:] * sh[:-1] * DZ ** 2) * q
    out = {}
    for name, c in (("A", cL), ("B", cR)):
        rows = []
        for i in range(N):
            d = 1.0 - c * (sup[i - 1] + sub[i]) if 0 < i < N - 1 else 1.0
            if name == "A":
                u = c * sup[i] if 0 < i < N - 1 else 0.0
                l = c * sub[i - 1] if 0 < i < N - 1 else 0.0
            else:
                u = c * sup[i - 1] if 0 < i < N - 1 else 0.0
                l = c * sub[i] if 0 < i < N - 1 else 0.0
            rows.append((d, u, l))
        out[name] = rows
    return out


def cap_reflection(m, theta_deg):
    """Steady-state plane-wave reflection |R| of the two-pole cap operator."""
    N = m.Nz
    Nz = m.Nz_phys
    ncap = N - Nz
    kdv = K0 * np.sin(np.deg2rad(theta_deg)) * DZ
    q = 1.0 / (K0 ** 2 * DZ ** 2)
    sm = 4.0 * np.sin(kdv / 2.0) ** 2 * q
    ops = [row_coeffs(m, cL, cR) for cL, cR in zip(m.cL, m.cR)]
    lam1 = (1.0 - m.cR[0] * sm) / (1.0 - m.cL[0] * sm)
    lam = lam1 * (1.0 - m.cR[1] * sm) / (1.0 - m.cL[1] * sm)
    n = ncap - 1
    ncol = 1 + 2 * n
    M = np.zeros((2 * ncap, ncol), dtype=complex)
    rhs = np.zeros(2 * ncap, dtype=complex)
    inc = lambda j: np.exp(1j * kdv * j)
    ref = lambda j: np.exp(-1j * kdv * j)

    def psi_coeff(j, eq, coef):
        if j < 0 or j == N - 1:
            return
        if j < Nz:
            M[eq, 0] += coef * ref(j)
            rhs[eq] -= coef * inc(j)
        else:
            M[eq, 1 + (j - Nz)] += coef

    def w_coeff(j, eq, coef):
        if j < 0 or j == N - 1:
            return
        if j < Nz:
            M[eq, 0] += coef * lam1 * ref(j)
            rhs[eq] -= coef * lam1 * inc(j)
        else:
            M[eq, 1 + n + (j - Nz)] += coef

    for p, i in enumerate(range(Nz - 1, N - 1)):
        dB, uB, lB = ops[0]["B"][i]
        dA, uA, lA = ops[0]["A"][i]
        psi_coeff(i, p, dB); psi_coeff(i + 1, p, uB); psi_coeff(i - 1, p, lB)
        w_coeff(i, p, -dA); w_coeff(i + 1, p, -uA); w_coeff(i - 1, p, -lA)
        e = ncap + p
        dB, uB, lB = ops[1]["B"][i]
        dA, uA, lA = ops[1]["A"][i]
        w_coeff(i, e, dB); w_coeff(i + 1, e, uB); w_coeff(i - 1, e, lB)
        psi_coeff(i, e, -lam * dA); psi_coeff(i + 1, e, -lam * uA)
        psi_coeff(i - 1, e, -lam * lA)
    x, res, rank, sv = np.linalg.lstsq(M, rhs, rcond=None)
    rr = float(np.linalg.norm(M @ x - rhs) / max(np.linalg.norm(rhs), 1e-300))
    return float(abs(x[0])), rr, int(rank)


def crossings(Rcab, Rcap, th):
    """All sign changes of Rcap - Rcab and the low-angle verdict."""
    d = Rcap - Rcab
    idx = np.where(np.diff(np.sign(d)) != 0)[0]
    out = []
    for j in idx:
        a, b = d[j], d[j + 1]
        t = a / (a - b) if a != b else 0.0
        out.append({"theta_deg": float(th[j] + t * (th[j + 1] - th[j])),
                    "below": "cap" if d[j] < 0 else "CAB",
                    "above": "cap" if d[j + 1] < 0 else "CAB"})
    return out


def high_angle_crossover(Rcap, band_level, th):
    """Smallest angle above which the cap stays below the CAB band level."""
    above = Rcap <= band_level
    # find the last index where the cap is above the band level
    bad = np.where(~above)[0]
    if bad.size == 0:
        return float(th[0])
    if bad[-1] >= len(th) - 1:
        return None
    return float(th[bad[-1] + 1])


def main():
    t00 = time.time()
    des = load_designs()
    out = {
        "config": {
            "f_Hz": 1e9, "k0": K0, "dz_m": DZ, "nu": NU, "m": 4,
            "cab_bands_deg": {"5-30": [5.0, 30.0], "2.5-30": [2.5, 30.0],
                              "1-30": [1.0, 30.0]},
            "cap_rows": [20, 40, 80], "cap_atten_neper": 12.0,
            "angles_deg": ANGLES,
            "cab_reflection": "pointwise |R| of the closed-form discrete law "
                              "at z = exp(i nu sin theta)",
            "cap_reflection": "steady-state plane-wave scattering of the "
                              "two-pole cap operator (exact code stencils); "
                              "validated against the beam measurements of "
                              "exp9/exp39/exp41",
        },
        "cab": {}, "cap": {}, "validation": {}, "crossover_deg": {},
        "crossover_scan": {}, "wall_s": {},
    }

    for tag, c in des.items():
        R = relation_reflection(c, kd(ANGLES))
        band = out["config"]["cab_bands_deg"][tag]
        th_band = np.linspace(band[0], band[1], 2001)
        Rb = relation_reflection(c, kd(th_band))
        out["cab"][tag] = {
            "c_re": [float(v.real) for v in c],
            "c_im": [float(v.imag) for v in c],
            "R": {f"{t:g}": float(v) for t, v in zip(ANGLES, R)},
            "R_dB": {f"{t:g}": float(20 * np.log10(max(v, 1e-300)))
                     for t, v in zip(ANGLES, R)},
            "band_max": float(Rb.max()),
            "band_max_dB": float(20 * np.log10(Rb.max())),
            "band_max_theta_deg": float(th_band[int(np.argmax(Rb))]),
        }
        print(f"CAB {tag:6s}: band max {out['cab'][tag]['band_max_dB']:.2f} dB "
              f"at {out['cab'][tag]['band_max_theta_deg']:.2f} deg")
        print("  R at 0.5,1,2,3,4,5: " + "  ".join(
            f"{t:g}:{out['cab'][tag]['R'][f'{t:g}']:.4e}" for t in
            (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)))

    print("\ncap scattering:")
    for ncap in (20, 40, 80):
        m = PE2DStretched(K0, DZ, NZ, DX, ncap=ncap, atten_neper=12.0)
        R = {}
        rr = {}
        for t in ANGLES:
            r, res, rank = cap_reflection(m, t)
            R[f"{t:g}"] = r
            rr[f"{t:g}"] = res
        # fine curve for the crossover (same grid as the CAB curves)
        thc = TH_FINE
        Rfine = np.empty(thc.size)
        for q, t in enumerate(thc):
            Rfine[q] = cap_reflection(m, t)[0]
        out["cap"][str(ncap)] = {
            "ncap": ncap,
            "R": R,
            "R_dB": {k: float(20 * np.log10(max(v, 1e-300)))
                     for k, v in R.items()},
            "scatter_residual": rr,
            "R_fine_theta": thc.tolist(),
            "R_fine": Rfine.tolist(),
        }
        out["crossover_scan"][str(ncap)] = {
            "theta": thc.tolist(), "R": Rfine.tolist()}
        print(f"  cap{ncap}: " + "  ".join(
            f"{t:g}:{R[f'{t:g}']:.4e}" for t in
            (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 30.0)))

    # ---- validation against the measured beam values -------------------
    meas = {20: {"5": 0.715157, "15": 0.142394, "30": 0.009713},
            40: {"5": 0.096861, "15": 0.007421, "30": 0.001362},
            80: {"5": 0.117464, "15": 0.001818, "30": 0.000169}}
    val = {}
    for ncap in (20, 40, 80):
        row = {}
        for t, mv in meas[ncap].items():
            sv = out["cap"][str(ncap)]["R"][t]
            row[t] = {"measured": mv, "scattering": sv,
                      "ratio": float(sv / mv)}
        val[str(ncap)] = row
        print(f"  validation cap{ncap}: " + "  ".join(
            f"{t}: meas {v['measured']:.4e} scat {v['scattering']:.4e} "
            f"ratio {v['ratio']:.3f}" for t, v in row.items()))
    out["validation"] = val

    # ---- crossovers -----------------------------------------------------
    # low-angle: is the cap ever better on [0.5, 5] deg?  high-angle: above
    # which angle does the cap stay below the CAB band maximum?
    lo = (TH_FINE >= 0.5) & (TH_FINE <= 5.0)
    for tag in des:
        Rcab_fine = relation_reflection(des[tag], kd(TH_FINE))
        row = {}
        hi = {}
        ratio = {}
        for ncap in (20, 40, 80):
            Rcap_fine = np.asarray(
                out["crossover_scan"][str(ncap)]["R"])
            row[str(ncap)] = crossings(Rcab_fine, Rcap_fine, TH_FINE)
            hi[str(ncap)] = high_angle_crossover(
                Rcap_fine, out["cab"][tag]["band_max"], TH_FINE)
            ratio[str(ncap)] = float(np.min(Rcap_fine[lo] / Rcab_fine[lo]))
            print(f"  {tag} vs cap{ncap}: low-angle min Rcap/Rcab on "
                  f"[0.5,5] = {ratio[str(ncap)]:.2f}; high-angle crossover "
                  f"{hi[str(ncap)]}")
        out["crossover_deg"][tag] = row
        out["high_angle_crossover_deg"] = out.get(
            "high_angle_crossover_deg", {})
        out["high_angle_crossover_deg"][tag] = hi
        out["low_angle_min_ratio"] = out.get("low_angle_min_ratio", {})
        out["low_angle_min_ratio"][tag] = ratio

    # practical lower limit: 20 dB and 30 dB levels of each design
    for tag in des:
        Rf = relation_reflection(des[tag], kd(TH_FINE))
        for lvl in (0.1, 0.0316, 0.01):
            k = np.where(Rf <= lvl)[0]
            out["cab"][tag][f"theta_at_R={lvl:g}"] = (
                float(TH_FINE[k[0]]) if k.size else None)
        print(f"  CAB {tag}: R<=0.1 from {out['cab'][tag]['theta_at_R=0.1']} deg, "
              f"R<=0.0316 from {out['cab'][tag]['theta_at_R=0.0316']} deg")

    # near-zero slope of 1 - |R| in radians: the CAB approaches R = 1 faster
    # than the caps, so there is no low-angle crossover above theta = 0
    nz = TH_FINE <= 0.25
    thr = np.deg2rad(TH_FINE[nz])
    slopes = {}
    for tag in des:
        Rf = relation_reflection(des[tag], kd(TH_FINE))
        slopes[f"cab_{tag}"] = float(np.polyfit(thr, 1.0 - Rf[nz], 1)[0])
    for ncap in (20, 40, 80):
        Rcap_fine = np.asarray(out["crossover_scan"][str(ncap)]["R"])
        slopes[f"cap{ncap}"] = float(np.polyfit(thr, 1.0 - Rcap_fine[nz], 1)[0])
    out["near_zero_slope_per_rad"] = slopes
    print("  near-zero slope of 1-|R| per rad: " + ", ".join(
        f"{k}={v:.1f}" for k, v in slopes.items()))

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
