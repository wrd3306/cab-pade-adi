# -*- coding: utf-8 -*-
"""exp34 -- root-radius (delta) robustness and the near-unit-circle poles.

Motivation
---------------------
The CAB roots are placed at radius ``1-delta``.  The poles of the reflection
function, ``1/r_j``, then approach the unit circle as ``delta -> 0``.  Does
boundary noise excite them, and does the march show slow growth?

This experiment
---------------
1. Designs the m=4 and m=6 minimax rows at
   delta in {1e-1, 1e-2, 1e-3, 1e-4, 1e-5} with the same protocol as
   ``exp8_cab_design.py`` (16 starts, p=32, 401 angles, seed 7).
2. Records the upgoing band maximum, the beam-averaged reflection at 5-30 deg,
   and the *downgoing* reflection near the reciprocal poles (the hazard side).
3. Computes one-step global diagnostics for each design:
   sigma_max, numerical abscissa, spectral radius, and the leading right
   singular vector (the worst one-step boundary-localised input).  The leading
   singular vector is N-independent in its top rows (checked at N=200, 400,
   800) and is embedded in the N=2000 working column.
4. Runs NSTEP steps (5e4 = 6.25 km) from boundary noise and from the leading singular
   vector for every design, recording the peak energy, its step, the final
   energy and the tail slope, and the decay times (return below one and below
   0.1 of the initial energy).

The answer expected from the theory: the poles are on the downgoing half
(z = e^{-i phi_j}/rho), where the reflection can be large, but the outgoing
half has R<1; the operator spectrum has no eigenvalue above one; the near-pole
structure shows up as a large boundary-layer transient, not as exponential
growth.  The experiment measures how that transient depends on delta.

Output: data/exp34_delta_robustness.json, the leading singular vectors
exp34_sv_m{m}_d{delta}.npy, and figures/exp34_delta_robustness.png.
"""
import os
import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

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
from pecore.cab import (relation_reflection, coeffs_from_roots, PE2DCAB)
from pecore.stability import (cab_step_matrix, svd_summary, abscissa,
                              spectrum_stats)

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
DZ = 0.05
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
NSTEP = 50000
REC = 100
SEED = 17
DELTAS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
OUT = os.path.join(DAT, "exp34_delta_robustness.json")
Z = np.arange(NZ) * DZ
TH_BAND = np.linspace(5.0, 30.0, 2001)
KD_BAND = K0 * np.sin(np.deg2rad(TH_BAND)) * DZ
TH_DOWN = np.linspace(-60.0, -1.0, 6001)
KD_DOWN = K0 * np.sin(np.deg2rad(TH_DOWN)) * DZ


def design(m, delta, nstart=16, seed=7, p=32.0):
    """The exp8 root-parameterised minimax, with radius 1-delta."""
    rng = np.random.default_rng(seed)
    th = np.linspace(5.0, 30.0, 401)
    kd = K0 * np.sin(np.deg2rad(th)) * DZ
    rho_max = 1.0 - delta
    best = None
    for _ in range(nstart):
        phi0 = np.radians(np.sort(rng.uniform(3.0, 34.0, m)))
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
    return c


def beam_avg(c, theta0, waist=10.0):
    kz0 = K0 * np.sin(np.deg2rad(theta0))
    kz = K0 * np.sin(np.deg2rad(np.linspace(0.0, 35.0, 7001)))
    wgt = np.exp(-(kz - kz0) ** 2 * waist ** 2 / 2.0)
    R = relation_reflection(c, kz * DZ)
    return float(np.sqrt(np.sum(R ** 2 * wgt) / np.sum(wgt)))


def diag_task(args):
    """One design: coefficients, one-step diagnostics, leading singular vector."""
    m, delta, c = args
    T = cab_step_matrix(400, DZ, K0, DX, c)
    sv = svd_summary(T, nkeep=1)
    v = sv["right_singular_vectors"][0]
    v = v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))]))
    v = v / np.max(np.abs(v))
    # embed in the working column (the vector is localised in the top rows)
    v_full = np.zeros(NZ, dtype=complex)
    ncopy = min(400, NZ)
    v_full[-ncopy:] = v[-ncopy:]
    st = spectrum_stats(T, top_k=6)
    bw = np.abs(T[-1, :])  # unused, kept for clarity
    down = relation_reflection(c, KD_DOWN)
    roots = np.roots(np.r_[1.0, c])
    key = f"m{m}_d{delta:.0e}".replace("+", "")
    np.save(os.path.join(DAT, f"exp34_sv_{key}.npy"), v_full)
    rec = {
        "m": m, "delta": delta, "key": key,
        "c_re": [float(x.real) for x in c],
        "c_im": [float(x.imag) for x in c],
        "root_abs": [float(abs(r)) for r in roots],
        "root_arg_deg": [float(np.degrees(np.angle(r))) for r in roots],
        "band_max_dB": float(20 * np.log10(relation_reflection(c, KD_BAND).max())),
        "theta_max_deg": float(TH_BAND[np.argmax(relation_reflection(c, KD_BAND))]),
        "R_at_5": float(relation_reflection(c, K0 * np.sin(np.deg2rad(5.0)) * DZ)),
        "R_at_20": float(relation_reflection(c, K0 * np.sin(np.deg2rad(20.0)) * DZ)),
        "R_at_30": float(relation_reflection(c, K0 * np.sin(np.deg2rad(30.0)) * DZ)),
        "beam_avg_5": beam_avg(c, 5.0),
        "beam_avg_20": beam_avg(c, 20.0),
        "beam_avg_30": beam_avg(c, 30.0),
        "downgoing_max_R": float(down.max()),
        "downgoing_argmax_deg": float(TH_DOWN[np.argmax(down)]),
        "down_at_minus_pole_deg": {
            f"{a:.2f}": float(relation_reflection(
                c, K0 * np.sin(np.deg2rad(-abs(a))) * DZ))
            for a in np.degrees(np.angle(roots))},
        "sigma_max": sv["sigma_max"],
        "sigma_2": sv["sigma_2"],
        "numerical_abscissa": abscissa(T),
        "spectral_radius": st["spectral_radius"],
        "n_above_1p1e12": st["n_above_1p1e12"],
        "top_boundary_eigenvalues": st["top_boundary_eigenvalues"],
        "sv_boundary_weight": {
            "top_row": float(abs(v_full[-1])),
            "top_10_rows_l2": float(np.sqrt(np.sum(np.abs(v_full[-10:]) ** 2))),
            "top_50_rows_l2": float(np.sqrt(np.sum(np.abs(v_full[-50:]) ** 2))),
        },
    }
    return rec


def launch(kind, m, delta, seed=SEED):
    rng = np.random.default_rng(seed + 100 * m)
    if kind == "noise":
        u = ((rng.standard_normal(NZ) + 1j * rng.standard_normal(NZ))
             * np.exp(-((Z - (ZMAX - 10.0)) / 10.0) ** 2) * 1e-3)
    elif kind == "sv":
        key = f"m{m}_d{delta:.0e}".replace("+", "")
        u = np.load(os.path.join(DAT, f"exp34_sv_{key}.npy"))
    else:
        raise ValueError(kind)
    u = np.asarray(u, dtype=complex).copy()
    u[0] = 0.0
    u *= 1.0 / np.max(np.abs(u))
    return u


def run_task(args):
    m, delta, kind, nsteps, c = args
    key = f"m{m}_d{delta:.0e}".replace("+", "")
    u0 = launch(kind, m, delta)
    E0 = float(np.sum(np.abs(u0) ** 2))
    mx0 = float(np.max(np.abs(u0)))
    mar = PE2DCAB(K0, DZ, NZ, DX, c)
    u = u0
    hist = []
    peakE, peakn, peakmx = 0.0, 0, 0.0
    t0 = time.time()
    diverged = False
    for k in range(1, nsteps + 1):
        u = mar.step(u)
        if not np.isfinite(u).all():
            diverged = True
            break
        if k % REC == 0 or k == nsteps:
            E = float(np.sum(np.abs(u) ** 2))
            mx = float(np.max(np.abs(u)))
            e = E / E0
            hist.append([k, e, mx / mx0])
            if e > peakE:
                peakE, peakn = e, k
            if mx / mx0 > peakmx:
                peakmx = mx / mx0
    wall = time.time() - t0
    tail = np.array(hist)
    sel = tail[:, 0] >= 0.8 * tail[-1, 0]
    slope = float(np.polyfit(tail[sel, 0], np.log(np.maximum(tail[sel, 1], 1e-300)), 1)[0])
    # decay times after the peak
    after = tail[tail[:, 0] >= peakn]
    def first_below(level):
        w = np.where(after[:, 1] < level)[0]
        return int(after[w[0], 0]) if w.size else None
    E_end = float(np.sum(np.abs(u) ** 2)) if not diverged else float("nan")
    rec = {
        "tag": f"{kind}_{key}", "m": m, "delta": delta, "kind": kind,
        "nsteps": nsteps, "E0": E0, "E_end": E_end,
        "E_end_over_E0": (E_end / E0 if np.isfinite(E_end) else None),
        "peak_E_over_E0": peakE, "peak_step": peakn,
        "peak_max_over_max0": peakmx,
        "final_max_over_max0": tail[-1, 2],
        "tail_logE_slope_per_step": slope,
        "step_below_1_after_peak": first_below(1.0),
        "step_below_0p1_after_peak": first_below(0.1),
        "diverged": diverged, "wall_s": wall,
        "hist_every": REC, "hist": hist[:],
    }
    print(f"  {rec['tag']:26s} peak={peakE:.3e}@{peakn:6d} "
          f"end={rec['E_end_over_E0']:.3e} slope={slope:+.1e} "
          f"({wall:.0f}s)", flush=True)
    return rec


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX, "Nz": NZ,
        "nsteps": NSTEP, "record_every": REC, "deltas": DELTAS,
        "band_deg": [5.0, 30.0], "seed_design": 7, "nstart": 16,
        "note": ("roots r_j = (1-delta) exp(i phi_j); poles 1/r_j are on the "
                 "downgoing half.  'downgoing_max_R' is max |R| over "
                 "theta in [-60,-1] deg; the upgoing band maximum is over "
                 "[5,30] deg.  The leading singular vector is computed at "
                 "N=400 (top rows are N-independent) and embedded in N=2000."),
    }, "designs": [], "runs": {}, "wall_s": {}}

    # ---- designs and one-step diagnostics (parallel) ----------------------
    tasks = []
    for delta in DELTAS:
        for m in (4, 6):
            c = design(m, delta)
            tasks.append((m, delta, c))
    print(f"== {len(tasks)} designs: one-step diagnostics ==", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(diag_task, t) for t in tasks]
        for f in as_completed(futs):
            recs.append(f.result())
    recs.sort(key=lambda r: (r["m"], -r["delta"]))
    out["designs"] = recs
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    for r in recs:
        print(f"  m={r['m']} delta={r['delta']:.0e}: band={r['band_max_dB']:.2f} dB, "
              f"down max={r['downgoing_max_R']:.2e} at {r['downgoing_argmax_deg']:.1f} deg, "
              f"sigma_max={r['sigma_max']:.3f}, abscissa={r['numerical_abscissa']:.3f}, "
              f"rho={r['spectral_radius']:.10f}", flush=True)

    # ---- long runs --------------------------------------------------------
    C = {(r["m"], r["delta"]): np.array(
        [complex(a, b) for a, b in zip(r["c_re"], r["c_im"])]) for r in recs}
    cases = []
    for delta in DELTAS:
        for m in (4, 6):
            for kind in ("noise", "sv"):
                cases.append((m, delta, kind, NSTEP, C[(m, delta)]))
    print(f"== {len(cases)} long runs ({NSTEP} steps), parallel ==", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(run_task, c) for c in cases]
        for f in as_completed(futs):
            rec = f.result()
            results[rec["tag"]] = rec
            out["runs"] = results
            with open(OUT, "w") as fh:
                json.dump(out, fh)
    out["runs"] = results
    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6))
    ax = axes[0, 0]
    for m, col in ((4, "C0"), (6, "C1")):
        ds = [r for r in recs if r["m"] == m]
        ax.semilogx([r["delta"] for r in ds], [r["band_max_dB"] for r in ds],
                    "o-", color=col, ms=4, label=f"$m={m}$")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel("band maximum of $|R|$ (dB)")
    ax.set_title("(a) upgoing band, $5^\\circ$--$30^\\circ$", fontsize=8)
    ax.invert_xaxis(); ax.grid(alpha=0.25); ax.legend(fontsize=6.5)

    ax = axes[0, 1]
    for m, col in ((4, "C0"), (6, "C1")):
        ds = [r for r in recs if r["m"] == m]
        ax.loglog([r["delta"] for r in ds], [r["downgoing_max_R"] for r in ds],
                  "o-", color=col, ms=4, label=f"$m={m}$")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel(r"$\max_{\theta\in[-60,-1]^\circ}|R|$")
    ax.set_title("(b) downgoing near-pole side", fontsize=8)
    ax.invert_xaxis(); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=6.5)

    ax = axes[1, 0]
    for m, col in ((4, "C0"), (6, "C1")):
        for kind, ls in (("noise", "--"), ("sv", "-")):
            vals = []
            for delta in DELTAS:
                key = f"{kind}_m{m}_d{delta:.0e}".replace("+", "")
                rec = results.get(key)
                vals.append(rec["peak_E_over_E0"] if rec else np.nan)
            ax.semilogx(DELTAS, vals, ls + "o", color=col, ms=3.5,
                        label=f"$m={m}$, {kind}")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel(r"peak $E/E_0$")
    ax.set_title("(c) peak energy, $10^5$ steps", fontsize=8)
    ax.invert_xaxis(); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=5.5)

    ax = axes[1, 1]
    for m, col in ((4, "C0"), (6, "C1")):
        for kind, ls in (("noise", "--"), ("sv", "-")):
            vals = []
            for delta in DELTAS:
                key = f"{kind}_m{m}_d{delta:.0e}".replace("+", "")
                rec = results.get(key)
                vals.append(rec["E_end_over_E0"] if rec else np.nan)
            ax.semilogx(DELTAS, vals, ls + "o", color=col, ms=3.5,
                        label=f"$m={m}$, {kind}")
    ax.axhline(1.0, color="0.4", lw=0.6, ls=":")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel(r"$E_{\rm end}/E_0$")
    ax.set_title("(d) end energy, $10^5$ steps", fontsize=8)
    ax.invert_xaxis(); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=5.5)
    fig.tight_layout(pad=0.5)
    p = os.path.join(FIG, "exp34_delta_robustness.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
