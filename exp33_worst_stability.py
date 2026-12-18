# -*- coding: utf-8 -*-
"""exp33 -- worst-case (non-normal) stability tests of the CAB row.

Motivation
---------------
The plane-wave theory and the energy identity are per-mode statements.  A
finite column is a non-normal operator, so a boundary row whose reflection is
below one for every upgoing mode need not be contractive for arbitrary initial
data.  This experiment computes global diagnostics and runs the worst cases:

  * one-step operator T = A2^-1 B2 A1^-1 B1 for the working m=4 and m=6 designs;
    spectral radius, numerical abscissa and singular values;
  * initial data concentrated on the boundary (random, spike), multi-mode
    superpositions (upgoing and two-sided), a downgoing packet near the
    reciprocal-pole angles, and the leading right singular vector of T;
  * long marches (1e5 steps = 12.5 km on the working grid) recording the peak
    and final energy and amplitude.

The leading singular vector is the worst one-step input: it is localised in
the top ten rows.  It is amplified by sigma_max in one step and by a large
factor over the first ~100 steps, then decays; the long-run behaviour is
bounded but the transient is not.  Random boundary noise and multi-mode data
decay.  These are empirical observations, not a theorem.

Output: data/exp33_worst_stability.json and the leading singular
vectors (exp33_sv_m4.npy, exp33_sv_m6.npy) used by the long runs.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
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
NSTEP = 100000
REC = 100
SEED = 11
OUT = os.path.join(DAT, "exp33_worst_stability.json")

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C = {r["m"]: np.array([complex(a, b) for a, b in
                       zip(r["c_re"], r["c_im"])]) for r in DES}
Z = np.arange(NZ) * DZ


def launch(kind, m, seed=SEED):
    """Normalised test fields on the working column."""
    rng = np.random.default_rng(seed + 100 * m)
    if kind == "boundary_random":
        u = ((rng.standard_normal(NZ) + 1j * rng.standard_normal(NZ))
             * np.exp(-((Z - (ZMAX - 10.0)) / 10.0) ** 2) * 1e-3)
    elif kind == "boundary_spike":
        u = np.zeros(NZ, dtype=complex)
        u[-1] = u[-2] = u[-3] = 1.0
    elif kind == "multimode_up":
        u = np.zeros(NZ, dtype=complex)
        for th in np.linspace(1.0, 60.0, 31):
            u += np.exp(1j * (K0 * np.sin(np.deg2rad(th)) * Z
                              + rng.uniform(0, 2 * np.pi)))
        u *= np.exp(-((Z - (ZMAX - 20.0)) / 20.0) ** 2)
    elif kind == "multimode_pm":
        u = np.zeros(NZ, dtype=complex)
        for th in np.linspace(-60.0, 60.0, 61):
            u += np.exp(1j * (K0 * np.sin(np.deg2rad(th)) * Z
                              + rng.uniform(0, 2 * np.pi)))
        u *= np.exp(-((Z - (ZMAX - 20.0)) / 20.0) ** 2)
    elif kind == "downgoing_m5_m30":
        u = np.zeros(NZ, dtype=complex)
        for th in -np.linspace(5.0, 30.0, 26):
            u += np.exp(1j * (K0 * np.sin(np.deg2rad(th)) * Z
                              + rng.uniform(0, 2 * np.pi)))
        u *= np.exp(-((Z - (ZMAX - 20.0)) / 20.0) ** 2)
    elif kind == "leading_sv":
        u = np.load(os.path.join(DAT, f"exp33_sv_m{m}.npy"))
    else:
        raise ValueError(kind)
    u = np.asarray(u, dtype=complex).copy()
    u[0] = 0.0
    u *= 1.0 / np.max(np.abs(u))
    return u


def run_case(args):
    kind, m, nsteps, seed = args
    c = C[m]
    u = launch(kind, m, seed)
    E0 = float(np.sum(np.abs(u) ** 2))
    mx0 = float(np.max(np.abs(u)))
    mar = PE2DCAB(K0, DZ, NZ, DX, c)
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
    # tail slope of log(E/E0) over the last 20% of the run
    tail = np.array(hist)
    sel = tail[:, 0] >= 0.8 * tail[-1, 0]
    slope = float(np.polyfit(tail[sel, 0], np.log(np.maximum(tail[sel, 1], 1e-300)), 1)[0])
    E_end = float(np.sum(np.abs(u) ** 2)) if not diverged else float("nan")
    rec = {
        "tag": f"{kind}_m{m}", "kind": kind, "m": m, "nsteps": nsteps,
        "E0": E0, "E_end": E_end,
        "E_end_over_E0": (E_end / E0 if np.isfinite(E_end) else None),
        "peak_E_over_E0": peakE, "peak_step": peakn,
        "peak_max_over_max0": peakmx,
        "final_max_over_max0": hist[-1][2] if hist else None,
        "tail_logE_slope_per_step": slope,
        "diverged": diverged, "wall_s": wall,
        "hist_every": REC, "hist": hist[:],
    }
    print(f"  {rec['tag']:28s} peak E/E0={peakE:.3e} @ {peakn:6d}  "
          f"end E/E0={rec['E_end_over_E0']:.3e}  tail slope={slope:+.2e}  "
          f"({wall:.0f}s)", flush=True)
    return rec


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX,
        "Nz": NZ, "nsteps": NSTEP, "record_every": REC,
        "launch": ("boundary_random: 1e-3 complex noise on the top 10 m; "
                   "boundary_spike: rows N-1,N-2,N-3; multimode_up: 31 "
                   "angles 1-60 deg; multimode_pm: 61 angles -60..60 deg; "
                   "downgoing_m5_m30: 26 angles -5..-30 deg; leading_sv: "
                   "leading right singular vector of the one-step operator. "
                   "All fields are normalised to max|u|=1 and u_0=0."),
        "note": ("T = A2^-1 B2 A1^-1 B1 for the two-pole split-step Pade(2,2) "
                 "scheme; per-mode reflection < 1 does not imply a norm bound "
                 "for T.  The leading singular vector is the worst one-step "
                 "input; the long runs test whether the transient is bounded "
                 "in energy over 1e5 steps."),
    }, "one_step": {}, "runs": {}, "wall_s": {}}

    # ---- one-step global diagnostics -------------------------------------
    print("== one-step operator diagnostics ==", flush=True)
    for m in (4, 6):
        # The leading singular vector is localised in the top ten rows and is
        # N-independent there (checked at N=200, 400, 800: sigma_max agrees to
        # 1e-9 and the top ten entries to 1e-6).  We compute it on N=400 and
        # embed it in the working N=2000 column; a dense N=2000 SVD is only
        # an order of magnitude slower and adds nothing to the worst case.
        Nsv = 400
        T = cab_step_matrix(Nsv, DZ, K0, DX, C[m])
        sv = svd_summary(T, nkeep=1)
        v = sv["right_singular_vectors"][0]
        v = v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))]))
        v = v / np.max(np.abs(v))
        v_full = np.zeros(NZ, dtype=complex)
        v_full[-Nsv:] = v
        np.save(os.path.join(DAT, f"exp33_sv_m{m}.npy"), v_full)
        Ts = T
        out["one_step"][f"m{m}"] = {
            "N_svd": Nsv, "sigma_max": sv["sigma_max"],
            "sigma_2": sv["sigma_2"],
            "singular_values_head": sv["singular_values_head"],
            "numerical_abscissa": abscissa(T),
            "N_independence": {str(n): float(svd_summary(
                cab_step_matrix(n, DZ, K0, DX, C[m]), nkeep=1)["sigma_max"])
                for n in (200, 400, 800)},
            "sv_boundary_weight": {
                "top_row": float(abs(v_full[-1])),
                "top_10_rows_l2": float(np.sqrt(np.sum(np.abs(v_full[-10:]) ** 2))),
                "top_50_rows_l2": float(np.sqrt(np.sum(np.abs(v_full[-50:]) ** 2))),
            },
            "spectrum_N400": spectrum_stats(Ts, top_k=6),
        }
        print(f"  m={m}: sigma_max={sv['sigma_max']:.6f}  "
              f"abscissa={out['one_step'][f'm{m}']['numerical_abscissa']:.6f}  "
              f"top10 weight={out['one_step'][f'm{m}']['sv_boundary_weight']['top_10_rows_l2']:.6f}  "
              f"rho(T)={out['one_step'][f'm{m}']['spectrum_N400']['spectral_radius']:.12f}  "
              f"N-indep={out['one_step'][f'm{m}']['N_independence']}",
              flush=True)
        del T, Ts

    # ---- long runs --------------------------------------------------------
    cases = []
    for kind in ("boundary_random", "boundary_spike", "multimode_up",
                 "multimode_pm", "downgoing_m5_m30", "leading_sv"):
        cases.append((kind, 4, NSTEP, SEED))
    for kind in ("boundary_random", "multimode_pm", "downgoing_m5_m30",
                 "leading_sv"):
        cases.append((kind, 6, NSTEP, SEED))
    print(f"== {len(cases)} long runs (1e5 steps each), parallel ==", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(run_case, c) for c in cases]
        for f in as_completed(futs):
            rec = f.result()
            results[rec["tag"]] = rec
            with open(OUT, "w") as fh:
                json.dump({**out, "runs": results}, fh)
    out["runs"] = results
    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    styles = {"boundary_random": ("C0", "-"), "boundary_spike": ("C2", "-."),
              "multimode_up": ("C3", "--"), "multimode_pm": ("C4", ":"),
              "downgoing_m5_m30": ("C5", (0, (3, 1, 1, 1))),
              "leading_sv": ("C1", "-")}
    labels = {"boundary_random": "boundary noise",
              "boundary_spike": "boundary spike",
              "multimode_up": "modes $1^\\circ$--$60^\\circ$",
              "multimode_pm": "modes $\\pm60^\\circ$",
              "downgoing_m5_m30": "downgoing $-5^\\circ$--$-30^\\circ$",
              "leading_sv": "leading singular vector"}
    for ax, m in zip(axes, (4, 6)):
        for kind, (col, ls) in styles.items():
            rec = results.get(f"{kind}_m{m}")
            if rec is None:
                continue
            h = np.array(rec["hist"])
            ax.semilogy(h[:, 0], np.maximum(h[:, 1], 1e-6), color=col,
                        linestyle=ls, lw=1.1, label=labels[kind])
        ax.axhline(1.0, color="0.4", lw=0.6, ls=":")
        ax.set_xlabel("range step")
        ax.set_ylabel(r"column energy $E/E_0$")
        ax.set_title(f"({'a' if m == 4 else 'b'}) CAB $m={m}$",
                     fontsize=8)
        ax.set_xlim(0, NSTEP)
        ax.set_ylim(1e-4, 1e5)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=5.2, loc="lower left", ncol=1)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp33_worst_stability.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
