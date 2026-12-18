# -*- coding: utf-8 -*-
"""exp37 -- strong refractivity gradient adjacent to the upper boundary .

A 30 m / 50 M-unit evaporation duct at 1 GHz is run to 5 km on the working grid
(dz=0.05 m, dx=10 m, Zmax=100 m), with a strong gradient layer placed directly
below the upper boundary:

    n(z) = n_duct(z) + A * 0.5 * (1 + tanh((z - z_g)/w)),  z_g=88 m, w=2 m.

At z=100 m the layer has added A to n; its maximum gradient is A/(2w), i.e.
A=2e-3 gives dN/dz ~ 500 N/m = 5e5 N/km (modified refractivity ~5e5 M/km),
about 10^3 times a typical duct gradient, an extreme stress test.  The sign
matters: A>0 raises n toward the top and bends rays upward (more flux reaches
the boundary, at steeper angles); A<0 lowers n toward the top and bends rays
downward (less flux, concentrated at grazing angles below the 5 deg band
edge).  The reference is an odd-extended spectral march on a 300 m column
with the same profile, so the boundary at 100 m is inside the reference, not
at its edge.

For each sign and strength the experiment compares the ghost row, the CAB
designed on 5-30 deg, and CABs designed on 2.5-30, 1-30 and 5-45 deg, and
records the angular content of the reference flux in a 40 m window below the
boundary.  The output quantifies the band margin needed when the gradient
near the top is strong.

Output: data/exp37_strong_gradient.json and
figures/exp37_strong_gradient.png.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import relation_reflection, coeffs_from_roots, PE2DCAB

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
RANGE = 5000.0
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z_ANT = 10.0
WAIST = 8.0
ZG = 88.0
WG = 2.0
A_LIST = [0.0, 5e-4, 1e-3, 2e-3, -5e-4, -1e-3, -2e-3]
NSTEP = int(round(RANGE / DX))
OUT = os.path.join(DAT, "exp37_strong_gradient.json")
Z = np.arange(NZ) * DZ
TH_BAND = np.linspace(5.0, 30.0, 2001)
KD_BAND = K0 * np.sin(np.deg2rad(TH_BAND)) * DZ


def profile(z, A):
    n = pc.evaporation_duct(z, 30.0, 50e-6)
    return n + A * 0.5 * (1.0 + np.tanh((z - ZG) / WG))


def design(m, band, delta=1e-3, nstart=16, seed=7, p=32.0):
    rng = np.random.default_rng(seed)
    rho_max = 1.0 - delta
    th = np.linspace(band[0], band[1], 401)
    kd = K0 * np.sin(np.deg2rad(th)) * DZ
    best = None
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
    rf = relation_reflection(c, beval(band))
    return c, float(20 * np.log10(rf.max()))


def beval(band):
    th = np.linspace(band[0], band[1], 2001)
    return K0 * np.sin(np.deg2rad(th)) * DZ


def rms_db(u, uref, mask):
    d = 20 * np.log10(np.maximum(np.abs(u), 1e-12))
    dr = 20 * np.log10(np.maximum(np.abs(uref), 1e-12))
    return float(np.sqrt(np.mean((d[mask] - dr[mask]) ** 2)))


def launch(z):
    kz = 0.0
    u = np.exp(-((z - Z_ANT) / WAIST) ** 2).astype(complex)
    u[0] = 0.0
    return u


def angular_content(u, z, k0, z_lo=60.0, z_hi=100.0):
    """Flux angular content in a 40 m window below the boundary.

    The windowed field is Fourier transformed in z; the upgoing flux spectral
    density is taken as k_z |U(k_z)|^2 for k_z>0.  Fractions are reported for
    elevation below 2.5, 5, 10 deg and above 30 deg.
    """
    sel = (z >= z_lo) & (z <= z_hi)
    zz = z[sel]
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * (zz - z_lo) / (z_hi - z_lo)))
    U = np.fft.fft(u[sel] * w)
    kz = 2.0 * np.pi * np.fft.fftfreq(zz.size, d=z[sel][1] - z[sel][0])
    S = np.where(kz > 0, kz * np.abs(U) ** 2, 0.0)
    th = np.degrees(np.arcsin(np.clip(kz / k0, -1.0, 1.0)))
    tot = float(S.sum())
    if tot <= 0:
        return {}
    return {
        "frac_theta_lt_2p5": float(S[th < 2.5].sum() / tot),
        "frac_theta_lt_5": float(S[th < 5.0].sum() / tot),
        "frac_theta_lt_10": float(S[th < 10.0].sum() / tot),
        "frac_theta_gt_30": float(S[th > 30.0].sum() / tot),
        "upgoing_flux_share": float(S.sum()),
    }


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX,
        "Nz": NZ, "range_m": RANGE, "nsteps": NSTEP, "z_ant_m": Z_ANT,
        "waist_m": WAIST, "duct": "30 m, 50 ppm", "z_g": ZG, "w_g": WG,
        "A_list": A_LIST,
        "gradient_max_per_m": {str(A): A / (2.0 * WG) for A in A_LIST},
        "reference": "odd-extended SSFT, 300 m column, 200-row taper",
        "note": ("CAB bands are designed at nu=k0 dz of the working grid; "
                 "the 5-30 design is the paper's working design.  The band "
                 "maxima are recorded per design."),
    }, "designs": {}, "cases": {}, "reference_convergence": {}, "wall_s": {}}

    bands = [(5.0, 30.0), (2.5, 30.0), (1.0, 30.0), (5.0, 45.0)]
    C = {}
    for band in bands:
        c, lv = design(4, band)
        C[band] = c
        out["designs"][str(band)] = {
            "c_re": [float(v.real) for v in c],
            "c_im": [float(v.imag) for v in c],
            "band_max_dB": lv,
            "R_at_5": float(relation_reflection(c, K0 * np.sin(np.deg2rad(5.0)) * DZ)),
        }
        print(f"design {band}: max={lv:.2f} dB", flush=True)

    # reference column 300 m
    ZR = 300.0
    NZR = int(round(ZR / DZ))
    zr = np.arange(NZR) * DZ
    u0r = launch(zr)

    for A in A_LIST:
        n2r = profile(zr, A) ** 2
        t0 = time.time()
        ss = pc.SSFTDirichlet(K0, DZ, NZR, DX, n2=n2r, ntaper=200)
        ur, _ = ss.run(u0r, NSTEP)
        tref = time.time() - t0
        # reference at 200 m as a convergence check
        NZR2 = int(round(200.0 / DZ))
        zr2 = np.arange(NZR2) * DZ
        u0r2 = launch(zr2)
        ss2 = pc.SSFTDirichlet(K0, DZ, NZR2, DX, n2=profile(zr2, A) ** 2, ntaper=200)
        ur2, _ = ss2.run(u0r2, NSTEP)
        d_ref = 20 * np.log10(np.maximum(np.abs(ur[:NZ]), 1e-12))
        d_ref2 = 20 * np.log10(np.maximum(np.abs(ur2[:NZ]), 1e-12))
        core = (Z <= 40.0) & (d_ref > -40.0)
        full = (Z <= 100.0) & (d_ref > -40.0)
        refconv = {
            "core_rms_300_vs_200_dB": float(np.sqrt(np.mean((d_ref[core] - d_ref2[core]) ** 2))),
            "full_rms_300_vs_200_dB": float(np.sqrt(np.mean((d_ref[full] - d_ref2[full]) ** 2))),
            "power_0_100_300": float(np.sum(np.abs(ur[:NZ]) ** 2) / np.sum(np.abs(u0r) ** 2)),
            "power_0_100_200": float(np.sum(np.abs(ur2[:NZ]) ** 2) / np.sum(np.abs(u0r2) ** 2)),
            "angular_content_top": angular_content(ur[:NZ], Z, K0),
            "reference_peak": float(np.max(np.abs(ur[:NZ]))),
            "reference_wall_s": tref,
        }
        out["reference_convergence"][str(A)] = refconv
        print(f"A={A:+.1e}: ref 300 vs 200 core={refconv['core_rms_300_vs_200_dB']:.2f} dB, "
              f"flux<5deg={refconv['angular_content_top'].get('frac_theta_lt_5', float('nan')):.2f}, "
              f"flux>30deg={refconv['angular_content_top'].get('frac_theta_gt_30', float('nan')):.2f}",
              flush=True)

        n2p = profile(Z, A) ** 2

        def run_pe(kind, m=4, c=None):
            if kind == "ghost":
                mar = pc.PE2D(K0, DZ, NZ, DX, n2=n2p, top="robin", alpha0=K0)
            else:
                mar = PE2DCAB(K0, DZ, NZ, DX, c, n2=n2p)
            u = mar.initial_field(Z, Z_ANT, WAIST)
            p0 = float(np.sum(np.abs(u) ** 2))
            for _ in range(NSTEP):
                u = mar.step(u)
            u = np.asarray(u)
            return u, p0

        cases = {}
        u, p0 = run_pe("ghost")
        cases["ghost"] = {
            "core_rms_dB": rms_db(u, ur[:NZ], core),
            "full_rms_dB": rms_db(u, ur[:NZ], full),
            "power_ratio_0_100": float(np.sum(np.abs(u) ** 2) / p0),
            "max_amp_final": float(np.max(np.abs(u))),
        }
        for band in bands:
            u, p0 = run_pe("cab", c=C[band])
            cases[f"cab_{band[0]:g}_{band[1]:g}"] = {
                "core_rms_dB": rms_db(u, ur[:NZ], core),
                "full_rms_dB": rms_db(u, ur[:NZ], full),
                "power_ratio_0_100": float(np.sum(np.abs(u) ** 2) / p0),
                "max_amp_final": float(np.max(np.abs(u))),
            }
        out["cases"][str(A)] = cases
        print(f"  ghost core={cases['ghost']['core_rms_dB']:.2f} dB; " +
              " ".join(f"{k}: {v['core_rms_dB']:.2f}" for k, v in cases.items() if k != "ghost"),
              flush=True)
        with open(OUT, "w") as fh:
            json.dump(out, fh)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    # ---- figure -----------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.2))
    As = A_LIST
    for band, col, lab in (((5.0, 30.0), "C0", "CAB 5-30"),
                           ((2.5, 30.0), "C1", "CAB 2.5-30"),
                           ((1.0, 30.0), "C2", "CAB 1-30"),
                           ((5.0, 45.0), "C3", "CAB 5-45")):
        key = f"cab_{band[0]:g}_{band[1]:g}"
        a1.plot(1e3 * np.array(As), [out["cases"][str(A)][key]["core_rms_dB"]
                                     for A in As], "o-", color=col, ms=4,
                lw=1.0, label=lab)
    a1.plot(1e3 * np.array(As), [out["cases"][str(A)]["ghost"]["core_rms_dB"]
                                 for A in As], "s--", color="0.4", ms=4,
            lw=1.0, label="ghost")
    a1.set_xlabel(r"top-layer index increment $A$ ($\times10^{-3}$)")
    a1.set_ylabel("core RMS vs tall reference (dB)")
    a1.set_title("(a) duct core error", fontsize=8)
    a1.grid(alpha=0.25); a1.legend(fontsize=5.8)

    for A in A_LIST:
        fr = out["reference_convergence"][str(A)]["angular_content_top"]
        a2.plot([A * 1e3], [fr.get("frac_theta_lt_5", np.nan)], "o", color="C1",
                ms=4)
        a2.plot([A * 1e3], [fr.get("frac_theta_gt_30", np.nan)], "s", color="C3",
                ms=4)
    a2.set_xlabel(r"$A$ ($\times10^{-3}$)")
    a2.set_ylabel("fraction of upgoing flux")
    a2.set_title("(b) flux content at the boundary", fontsize=8)
    a2.grid(alpha=0.25)
    a2.plot([], [], "o", color="C1", label=r"$\theta<5^\circ$")
    a2.plot([], [], "s", color="C3", label=r"$\theta>30^\circ$")
    a2.legend(fontsize=6.0)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp37_strong_gradient.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
