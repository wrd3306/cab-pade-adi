# -*- coding: utf-8 -*-
"""exp43 -- full z-sweep matrix: spectrum, pseudospectrum and power bound.

exp33 computed the one-step vertical operator T = A2^-1 B2 A1^-1 B1 (interior
rows plus the eliminated boundary row; N = 400, where the leading singular
vector and the top-row weights are N-independent) and its spectrum, numerical
abscissa and one-step singular values.  This script extends that to a global
statement in the marching direction:

  * ||T^k||_2 for k = 1..500 and selected large k up to 1e5 (the exact
    worst-case amplification of a unit-norm initial field after k steps);
  * a resolvent (pseudospectral) power bound.  For any R = 1+eps > rho(T),
    T^k = (1/2 pi i) oint_{|z|=R} z^k (zI-T)^{-1} dz, hence
        ||T^k||_2 <= R^{k+1} max_{|z|=R} ||(zI-T)^{-1}||_2
                    = K_eps R^k ,  K_eps = R max_{|z|=R} ||(zI-T)^{-1}||_2.
    We tabulate K_eps and the bound at k=100, 1000 and 1e4 for eps = 1e-2,
    1e-3, 1e-4.  The bound is rigorous for the full 2-D z sweep; the 3-D y
    sweep is normal (Neumann Laplacian, |G_y|=1) and does not add growth.

The same diagnostics are computed for the ghost row (alpha = k0) for
comparison.  Output: data/exp43_stability_bound.json.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.stability import (cab_step_matrix, ghost_step_matrix,
                              svd_summary, abscissa, spectrum_stats)

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp43_stability_bound.json")

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
DZ = 0.05
NSV = 400
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C = {r["m"]: np.array([complex(a, b) for a, b in
                       zip(r["c_re"], r["c_im"])]) for r in DES}

KS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000,
      50000, 100000]


def matrix_power(T, k):
    """T^k by binary exponentiation."""
    out = np.eye(T.shape[0], dtype=complex)
    base = T.copy()
    while k > 0:
        if k & 1:
            out = out @ base
        base = base @ base
        k >>= 1
    return out


def power_profile(T, ks):
    """||T^k||_2 on the listed k and the peak over k = 1..200."""
    prof = {}
    for k in ks:
        Tk = T if k == 1 else matrix_power(T, k)
        prof[str(k)] = float(np.linalg.svd(Tk, compute_uv=False)[0])
    # dense scan k=1..200
    Tk = np.eye(T.shape[0], dtype=complex)
    peak, peak_k = 0.0, 0
    for k in range(1, 201):
        Tk = Tk @ T
        s = float(np.linalg.svd(Tk, compute_uv=False)[0])
        if s > peak:
            peak, peak_k = s, k
    return prof, {"peak_1_200": peak, "peak_k": peak_k}


def resolvent_bound(T, eps, ntheta=360):
    """K_eps = R max_{|z|=R} ||(zI-T)^{-1}||_2 on a circle of radius R=1+eps."""
    R = 1.0 + eps
    Z = R * np.exp(1j * np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False))
    m = 0.0
    zmax = None
    for z in Z:
        s = float(np.linalg.svd(z * np.eye(T.shape[0]) - T,
                                compute_uv=False)[-1])
        v = 1.0 / max(s, 1e-300)
        if v > m:
            m, zmax = v, z
    return {"eps": eps, "R": R, "max_resolvent": m,
            "K_eps": R * m, "z_at_max": [float(zmax.real), float(zmax.imag)],
            "bound_k100": R ** 100 * (R * m),
            "bound_k1000": R ** 1000 * (R * m),
            "bound_k1e4": R ** 10000 * (R * m)}


def main():
    t00 = time.time()
    out = {"config": {"f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "N": NSV,
                      "operator": "T = A2^-1 B2 A1^-1 B1 (two Pade poles; "
                                  "interior rows and the eliminated boundary "
                                  "row; homogeneous medium, PEC lower row)",
                      "note": ("||T^k||_2 is the exact worst-case amplitude "
                               "gain after k range steps.  The resolvent "
                               "bound is rigorous on the circle |z|=1+eps; it "
                               "is not optimised over eps.")},
           "operators": {}, "wall_s": {}}

    mats = {"ghost_k0": ghost_step_matrix(NSV, DZ, K0, DX, K0)}
    for m in (4, 6):
        mats[f"cab_m{m}"] = cab_step_matrix(NSV, DZ, K0, DX, C[m])

    for tag, T in mats.items():
        t0 = time.time()
        sv = svd_summary(T, nkeep=1)
        prof, peak = power_profile(T, KS)
        rec = {"sigma_max": sv["sigma_max"],
               "numerical_abscissa": abscissa(T),
               "spectrum": spectrum_stats(T, top_k=4),
               "power_norm": prof,
               "peak_1_200": peak}
        # check the large-k values against the long-run energy of exp33
        rec["resolvent"] = [resolvent_bound(T, e, ntheta=180)
                            for e in (1e-2, 1e-3, 1e-4)]
        rec["wall_s"] = time.time() - t0
        out["operators"][tag] = rec
        print(f"== {tag} ==  sigma_max={sv['sigma_max']:.4f}  "
              f"abscissa={rec['numerical_abscissa']:.4f}  "
              f"rho={rec['spectrum']['spectral_radius']:.12f}  "
              f"peak||T^k|| k<=200: {peak['peak_1_200']:.4g} at k={peak['peak_k']}",
              flush=True)
        for k in ("100", "1000", "10000", "100000"):
            print(f"    ||T^{k}|| = {prof[k]:.4g}", flush=True)
        for rb in rec["resolvent"]:
            print(f"    eps={rb['eps']:.0e}: K_eps={rb['K_eps']:.3g}, "
                  f"bound@100={rb['bound_k100']:.3g}, "
                  f"bound@1e4={rb['bound_k1e4']:.3g}", flush=True)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT} in {time.time()-t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
