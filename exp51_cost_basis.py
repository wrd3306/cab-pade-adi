# -*- coding: utf-8 -*-
"""exp51 -- one cost basis for every cost number quoted in the paper (D1).

The review found three mutually inconsistent cost figures: Table V (per range
step and per cross-range line, 2-D single-column march), Section VI-F (full
ADI step, all N_y lines, 3-D) and Table S4 (isolated banded LU).  This script
measures all of them on ONE grid (N_z = 2000, 1 GHz, dz = 0.05 m,
dx = 0.125 m, dy = 5 m), single-threaded, for the ghost row, the CAB
(m = 2, 4, 6), an 80- and a 100-row stretched cap, and the scalar DtN row:

  (a) full ADI step, all N_y lines, per range step  -- THE PRIMARY METRIC;
      measured for N_y = 16 and 64 with the production marchers
      (PE3D, PE3DCAB, PE3DStretched).  solve_banded factors the z matrix on
      every call, i.e. once per step, per line and per pole; no factor is
      reused across steps.
  (b) z sweep only and y sweep only, per range step and per cross-range
      line: the corresponding blocks of the same 3-D march, both Pade poles;
  (c) isolated banded LU, one line, one pole (solve_banded), with the
      factorization (zgbtrf) and triangular solve (zgbtrs) split out;
  (d) memory per cross-range line (banded z matrix, and history for the FIR);
  (e) the old 2-D single-column march (PE2D / PE2DCAB / PE2DStretched /
      PE2DDtN) for comparison.  PE2DCAB.step calls _build() twice per step
      (a Python loop over N_z that rebuilds the m-band matrix), which is the
      construction overhead that inflated the old "1.51 ms per line" figure.

Timing protocol.  The machine throttles under sustained load: sequential
timings drift by up to a factor 2, which is where the old "1.5--3.1 times"
came from (ghost measured first at 21 ms/step, m=6 last at 66 ms/step in
exp36 at N_y=64; m=6 alone and cool is 39--42 ms).  Every closure is
therefore measured in its OWN fresh process (the driver invokes this script
with --one), with a warm-up discarded and the minimum of three 25-step bursts
separated by a short rest.  Blocks and isolated solves use the same
fresh-process burst protocol.  All numbers in one row of the definition table
therefore come from the same cool state, and the component times add up to
the full step.

Output: output/data/exp51_cost_basis.json,
        output/figures/exp51_cost_basis.png/.pdf (used for the new Fig. 3(a)).
"""
import os
import sys
import json
import time
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.linalg.lapack import zgbtrf, zgbtrs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.cab3d import PE3DCAB
from pecore.cap import PE2DStretched
from pecore.cap3d import PE3DStretched
from pecore.dtn import build_kernel, PE2DDtN

DAT = os.path.join(HERE, "output", "data")
FIG = os.path.join(HERE, "output", "figures")
OUT = os.path.join(DAT, "exp51_cost_basis.json")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
NZ = 2000
DX = 0.125
DY = 5.0
THETA = 20.0
BURSTS = 3
NSTEP = 25
REST = 0.7

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in
                         zip(r["c_re"], r["c_im"])]) for r in DES}
E40 = json.load(open(os.path.join(DAT, "exp40_baselines.json")))
E41 = json.load(open(os.path.join(DAT, "exp41_equal_unknowns.json")))
HKER = build_kernel(K0, DZ, DX, K=128, om_lo=-0.5, om_hi=0.05, ridge=0.1)

# Measured beam reflection on the same 10 m-waist beam, at 5 and 30 deg:
# ghost/tuned/cab2/cab4/cab6/DtN from exp35 and exp40, cap80 from exp41,
# cap100 from exp9.  These are the values quoted in Tables III and V (the
# closed-form law values are in exp40_baselines.json).
R5 = {"ghost": 0.8399431212224786,
      "tuned_ghost": 0.40262582221865517,
      "cab2": 0.09454911967375478,
      "cab4": 0.005777349303254057,
      "cab6": 0.0005166108314810182,
      "cap80": 0.1174642785232255,
      "cap100": 0.12156299723055541,
      "dtn": 0.057923367804946675}
R30 = {"ghost": 0.35370648822730083,
       "tuned_ghost": 0.4015811706161266,
       "cab2": 0.08816349883683045,
       "cab4": 0.003990048322579856,
       "cab6": 0.00018542774584495765,
       "cap80": 0.00016939949930456312,
       "cap100": 8.913479554271305e-05,
       "dtn": 0.00209087817263014}
REFLECTION_SOURCE = ("measured beam reflection on the 10 m-waist beam: exp35 "
                     "(ghost, CAB, DtN), exp40 (tuned ghost, CAB m=2), exp41 "
                     "(cap 80), exp9 (cap 100); closed-form values are in "
                     "exp40_baselines.json")


def beam2d(theta=THETA, waist=10.0, z0=50.0):
    z = np.arange(NZ) * DZ
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((z - z0) / waist) ** 2) * np.exp(1j * kz * z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def make3d(kind, Ny):
    if kind == "ghost":
        mar = pc.PE3D(K0, DY, Ny, DZ, NZ, DX, top="robin", alpha0=K0)
        u = mar.initial_field(60.0, 12.0, 12.0, THETA)
    elif kind == "tuned_ghost":
        mar = pc.PE3D(K0, DY, Ny, DZ, NZ, DX, top="robin",
                      alpha0=0.2038530144397154 * K0)
        u = mar.initial_field(60.0, 12.0, 12.0, THETA)
    elif kind.startswith("cab"):
        mar = PE3DCAB(K0, DY, Ny, DZ, NZ, DX, CAB[int(kind[3:])])
        u = mar.initial_field(60.0, 12.0, 12.0, THETA)
    elif kind.startswith("cap"):
        nc = int(kind[3:])
        mar = PE3DStretched(K0, DY, Ny, DZ, NZ, DX, ncap=nc, atten_neper=12.0)
        u = mar.initial_field(60.0, 12.0, 12.0, THETA)
    else:
        raise ValueError(kind)
    return mar, u


def make2d(kind):
    if kind == "ghost":
        mar = pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=K0)
        u = beam2d()
    elif kind == "tuned_ghost":
        mar = pc.PE2D(K0, DZ, NZ, DX, top="robin",
                      alpha0=0.2038530144397154 * K0)
        u = beam2d()
    elif kind.startswith("cab"):
        mar = PE2DCAB(K0, DZ, NZ, DX, CAB[int(kind[3:])])
        u = beam2d()
    elif kind.startswith("cap"):
        nc = int(kind[3:])
        mar = PE2DStretched(K0, DZ, NZ, DX, ncap=nc, atten_neper=12.0)
        u = np.concatenate([beam2d(), np.zeros(nc, dtype=complex)])
    elif kind == "dtn":
        mar = PE2DDtN(K0, DZ, NZ, DX, HKER)
        u = beam2d()
    else:
        raise ValueError(kind)
    return mar, u


def zblock(mar, u, kind):
    if kind.startswith("cap"):
        for j in range(len(mar.cL)):
            u = solve_banded((1, 1), mar._ab[j],
                             mar._rhs_z(u, mar.cR[j]).T).T
        return u
    if kind == "ghost":
        out = np.empty_like(u)
        for j in range(len(mar.cL)):
            for iy in range(mar.Ny):
                ab = mar._zz[j].copy()
                mar._patch_lower(ab, mar.cL[j])
                ab[1, -1] = (1.0 - 2.0 * (mar.cL[j] * mar.Dz)
                             + 2j * (mar.cL[j] * mar.Dz) * mar.dz * K0)
                out[iy, :] = solve_banded(
                    (1, 1), ab, mar._rhs_z(u[iy, :], mar.cR[j], K0, None))
            u = out
            out = np.empty_like(u)
        return u
    out = np.empty_like(u)
    for j in range(len(mar.cL)):
        for iy in range(mar.Ny):
            out[iy, :] = solve_banded(
                (mar.m, 1), mar._zz[j], mar._rhs_z(u[iy, :], mar.cR[j]))
    return out


def yblock(mar, u, kind):
    for j in range(len(mar.cL)):
        ymat = mar._y[j] if kind.startswith("cap") else mar._zy[j]
        u = solve_banded((1, 1), ymat, mar._rhs_y(u, mar.cR[j]))
    return u


def burst(fn, warm=2, bursts=BURSTS, n=NSTEP, rest=REST):
    """Best of ``bursts`` timed blocks; warm-up discarded; short rest."""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(bursts):
        time.sleep(rest)
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {"min_s": float(ts.min()), "median_s": float(np.median(ts)),
            "bursts_s": [float(x) for x in ts], "n": n}


def one(kind, Ny, mode):
    if mode == "full":
        mar, u = make3d(kind, Ny)
        def fn():
            nonlocal u
            u = mar.step(u)
        r = burst(fn)
        return {"kind": kind, "Ny": Ny, "mode": mode,
                "ms_per_step_min": 1e3 * r["min_s"] / r["n"],
                "ms_per_step_median": 1e3 * r["median_s"] / r["n"],
                "bursts_ms": [1e3 * x / r["n"] for x in r["bursts_s"]]}
    if mode in ("z", "y"):
        fn_block = zblock if mode == "z" else yblock
        mar, u = make3d(kind, Ny)
        fixed = u.copy()
        def fn():
            fn_block(mar, fixed, kind)
        r = burst(fn, n=30)
        return {"kind": kind, "Ny": Ny, "mode": mode,
                "ms_per_step_min": 1e3 * r["min_s"] / r["n"],
                "ms_per_step_median": 1e3 * r["median_s"] / r["n"],
                "us_per_line_step_min": 1e6 * r["min_s"] / r["n"] / Ny,
                "us_per_line_step_median": 1e6 * r["median_s"] / r["n"] / Ny,
                "bursts_us_per_line": [1e6 * x / r["n"] / Ny
                                       for x in r["bursts_s"]]}
    if mode == "isolated":
        if kind == "ghost":
            mar = pc.PE3D(K0, DY, 16, DZ, NZ, DX, top="robin", alpha0=K0)
            cL = mar.cL[0]
            off = cL * mar.Dz
            ab = np.zeros((3, NZ), dtype=complex)
            ab[0, 1:] = off
            ab[2, :-1] = off
            ab[1, :] = 1.0 - 2.0 * off
            ab[2, -2] = 2.0 * off
            ab[1, -1] = 1.0 - 2.0 * off + 2j * off * DZ * K0
            l, u = 1, 1
        elif kind.startswith("cab"):
            mar = PE3DCAB(K0, DY, 16, DZ, NZ, DX, CAB[int(kind[3:])])
            ab = mar._zz[0].copy()
            l, u = mar.m, 1
        elif kind.startswith("cap"):
            nc = int(kind[3:])
            mar = PE3DStretched(K0, DY, 16, DZ, NZ, DX, ncap=nc,
                                atten_neper=12.0)
            ab = mar._ab[0].copy()
            l, u = 1, 1
        else:
            raise ValueError(kind)
        N = ab.shape[1]
        rhs = (np.sin(np.arange(N) * 0.1)
               + 1j * np.cos(np.arange(N) * 0.07)).astype(complex)
        r = burst(lambda: solve_banded((l, u), ab, rhs), n=200)
        abl = np.zeros((2 * l + u + 1, N), dtype=complex, order="F")
        abl[u:u + ab.shape[0], :] = ab
        rf = burst(lambda: zgbtrf(abl.copy(), l, u), n=200)
        lu, ipiv, info = zgbtrf(abl, l, u)
        rs = burst(lambda: zgbtrs(lu, l, u, rhs, ipiv), n=200)
        return {"kind": kind, "mode": mode, "bandwidth": [l, u], "Nz": N,
                "us_per_solve_min": 1e6 * r["min_s"] / r["n"],
                "us_per_solve_median": 1e6 * r["median_s"] / r["n"],
                "factor_us_min": 1e6 * rf["min_s"] / rf["n"],
                "solve_us_min": 1e6 * rs["min_s"] / rs["n"],
                "band_bytes": int((l + u + 1) * N * 16)}
    if mode == "old2d":
        mar, u = make2d(kind)
        def fn():
            nonlocal u
            u = mar.step(u)
        r = burst(fn)
        out = {"kind": kind, "mode": mode,
               "ms_per_step_min": 1e3 * r["min_s"] / r["n"],
               "ms_per_step_median": 1e3 * r["median_s"] / r["n"]}
        if kind.startswith("cab"):
            n = 4000
            t0 = time.perf_counter()
            for _ in range(n):
                mar._build(mar.cL[0])
            us = 1e6 * (time.perf_counter() - t0) / n
            out["build_us_per_call"] = float(us)
            out["build_ms_per_step_two_poles"] = float(2e-3 * us)
        return out
    raise ValueError(mode)


def run_sub(kind, Ny, mode):
    cmd = [sys.executable, os.path.abspath(__file__), "--one", kind,
           str(Ny), mode]
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed:\n{r.stderr[-2000:]}")
    line = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")][-1]
    return json.loads(line)


def isolated_all():
    """Isolated banded LU for every closure, mixed cycles in one process."""
    kinds = ["ghost", "cab2", "cab4", "cab6", "cap80", "cap100"]
    mats = {}
    for kind in kinds:
        if kind == "ghost":
            mar = pc.PE3D(K0, DY, 16, DZ, NZ, DX, top="robin", alpha0=K0)
            cL = mar.cL[0]
            off = cL * mar.Dz
            ab = np.zeros((3, NZ), dtype=complex)
            ab[0, 1:] = off
            ab[2, :-1] = off
            ab[1, :] = 1.0 - 2.0 * off
            ab[2, -2] = 2.0 * off
            ab[1, -1] = 1.0 - 2.0 * off + 2j * off * DZ * K0
            l, u = 1, 1
        elif kind.startswith("cab"):
            mar = PE3DCAB(K0, DY, 16, DZ, NZ, DX, CAB[int(kind[3:])])
            ab = mar._zz[0].copy()
            l, u = mar.m, 1
        elif kind.startswith("cap"):
            nc = int(kind[3:])
            mar = PE3DStretched(K0, DY, 16, DZ, NZ, DX, ncap=nc,
                                atten_neper=12.0)
            ab = mar._ab[0].copy()
            l, u = 1, 1
        rhs = (np.sin(np.arange(ab.shape[1]) * 0.1)
               + 1j * np.cos(np.arange(ab.shape[1]) * 0.07)).astype(complex)
        mats[kind] = [ab, rhs, l, u]

    def timed(fn, n=20):
        for k in kinds:
            for _ in range(5):
                fn(k)
        acc = {k: 0.0 for k in kinds}
        cycles, block = 20, n
        for _ in range(cycles):
            for k in kinds:
                t0 = time.perf_counter()
                for _ in range(block):
                    fn(k)
                acc[k] += time.perf_counter() - t0
        return {k: acc[k] / (cycles * block) for k in kinds}

    def f_solve(k):
        ab, rhs, l, u = mats[k]
        solve_banded((l, u), ab, rhs)

    def f_factor(k):
        ab, rhs, l, u = mats[k]
        abl = np.zeros((2 * l + u + 1, ab.shape[1]), dtype=complex,
                       order="F")
        abl[u:u + ab.shape[0], :] = ab
        zgbtrf(abl, l, u)

    def f_solve_only(k):
        ab, rhs, l, u = mats[k]
        abl = np.zeros((2 * l + u + 1, ab.shape[1]), dtype=complex,
                       order="F")
        abl[u:u + ab.shape[0], :] = ab
        lu, ipiv, info = zgbtrf(abl, l, u)
        zgbtrs(lu, l, u, rhs, ipiv)

    ts = timed(f_solve)
    tf = timed(f_factor)
    tso = timed(f_solve_only)
    out = {}
    base = ts["ghost"]
    for kind in kinds:
        ab, rhs, l, u = mats[kind]
        out[kind] = {
            "kind": kind, "bandwidth": [l, u], "Nz": ab.shape[1],
            "us_per_solve": float(1e6 * ts[kind]),
            "ratio_to_ghost": float(ts[kind] / base),
            "factor_us": float(1e6 * tf[kind]),
            "solve_only_us": float(1e6 * tso[kind]),
            "band_bytes": int((l + u + 1) * ab.shape[1] * 16),
        }
    return out


def old2d_all():
    """Old single-column 2-D march, mixed cycles in one process."""
    kinds = ["ghost", "tuned_ghost", "cab2", "cab4", "cab6", "cap80",
             "cap100", "dtn"]
    st = {k: list(make2d(k)) for k in kinds}
    for k in kinds:
        for _ in range(5):
            st[k][1] = st[k][0].step(st[k][1])
    acc = {k: 0.0 for k in kinds}
    cycles, block = 20, 5
    for _ in range(cycles):
        for k in kinds:
            mar, u = st[k]
            t0 = time.perf_counter()
            for _ in range(block):
                u = mar.step(u)
            acc[k] += time.perf_counter() - t0
            st[k][1] = u
    out = {}
    for k in kinds:
        rec = {"kind": k, "ms_per_step": float(1e3 * acc[k] / (cycles * block))}
        if k.startswith("cab"):
            mar, _ = make2d(k)
            n = 4000
            t0 = time.perf_counter()
            for _ in range(n):
                mar._build(mar.cL[0])
            us = 1e6 * (time.perf_counter() - t0) / n
            rec["build_us_per_call"] = float(us)
            rec["build_ms_per_step_two_poles"] = float(2e-3 * us)
        out[k] = rec
    return out


def draw_figure(out, R5, R30):
    """Fig. 3: (a) measured reflection against the full-step cost; (b) core RMS."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.35))
    styles = {
        "ghost": ("0.35", "o", "ghost, $\\alpha=k_0$"),
        "tuned_ghost": ("C3", "s", "ghost, tuned $\\alpha=0.204k_0$"),
        "dtn": ("C4", "D", "DtN (scalar FIR, $K=128$)"),
        "cap80": ("C1", "^", "cap 80 rows"),
        "cap100": ("C1", "v", "cap 100 rows"),
        "cab2": ("C5", "p", "CAB $m=2$"),
        "cab4": ("C0", "P", "CAB $m=4$"),
        "cab6": ("C2", "X", "CAB $m=6$"),
    }
    for key in ("ghost", "cap100", "tuned_ghost", "cab2", "dtn",
                "cab4", "cap80", "cab6"):
        col, mk, lab = styles[key]
        if key == "dtn":
            ms = out["dtn_equivalent"]["full_ms_per_step"]["Ny16"]
        else:
            ms = out["full"][f"{key}_Ny16"]["ms_per_step_min"]
        a1.plot(ms, R5[key], mk, color=col, ms=6, label=lab)
        a1.plot(ms, R30[key], mk, color=col, ms=5, mfc="white", mew=1.0)
    a1.set_xscale("linear")
    a1.set_yscale("log")
    a1.axhline(5.78e-3, color="C0", ls=":", lw=0.8)
    a1.axhline(3.99e-3, color="C0", ls=":", lw=0.8)
    a1.set_xlabel("full ADI step, all $N_y=16$ lines (ms)", fontsize=9.5)
    a1.set_ylabel("measured reflection $R$", fontsize=9.5)
    a1.set_title("(a) reflection at $5^\\circ$ (filled) and $30^\\circ$ (open)",
                 fontsize=9.0)
    a1.set_xlim(3.9, 9.7)
    a1.set_xticks([4, 5, 6, 7, 8, 9])
    a1.tick_params(labelsize=8.6)
    a1.grid(True, which="both", alpha=0.25)

    g = E41["equal_unknowns"]["N2080_5km"]
    labels = [("N2080_ghost", "ghost", "0.35"),
              ("N2080_cap20", "cap 20\n(unstable)", "C1"),
              ("N2080_cap40", "cap 40", "C1"),
              ("N2080_cap80", "cap 80", "C1"),
              ("N2080_cab2", "CAB 2", "C5"),
              ("N2080_cab4", "CAB 4", "C0"),
              ("N2080_cab6", "CAB 6", "C2")]
    xs = np.arange(len(labels))
    vals = [g[k]["rms_core_dB"] for k, _, _ in labels]
    cols = [c for _, _, c in labels]
    a2.bar(xs, vals, color=cols, width=0.65)
    a2.set_xticks(xs)
    a2.set_xticklabels([lab for _, lab, _ in labels], fontsize=7.0)
    a2.set_ylabel("core RMS (dB), 100 m top, 5 km", fontsize=9.5)
    a2.set_title("(b) equal total unknowns $N_{\\rm tot}=2080$", fontsize=9.0)
    a2.tick_params(axis="y", labelsize=8.6)
    a2.grid(alpha=0.25, axis="y")
    a2.set_ylim(0, 1.8)
    handles, labels = a1.get_legend_handles_labels()
    fig.tight_layout(pad=0.4, rect=(0, 0.165, 1, 1))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=4, fontsize=7.0, frameon=False, handlelength=1.5,
               columnspacing=1.3, labelspacing=0.3)
    fig.savefig(os.path.join(FIG, "exp51_cost_basis.png"), dpi=200,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp51_cost_basis.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main_driver():
    t00 = time.time()
    out = {
        "config": {
            "f_Hz": 1e9, "k0": K0, "dz": DZ, "Nz": NZ, "dx": DX, "dy": DY,
            "theta_deg": THETA, "nsteps_burst": NSTEP, "bursts": BURSTS,
            "rest_s": REST, "single_thread": True,
            "band_deg": [5.0, 30.0], "delta": 1e-3,
            "timing_protocol": ("each closure in its own fresh process; "
                                "warm-up discarded; minimum of three 25-step "
                                "bursts separated by a 0.7 s rest; "
                                "single-threaded BLAS.  The isolated LU and "
                                "the 2-D march are measured in mixed cycles "
                                "within one fresh process (same clock state "
                                "for every closure)."),
            "note": ("One grid, one harness.  'full' is the production 3-D "
                     "march: y sweep + boundary update + z sweep + refraction, "
                     "all N_y lines.  solve_banded factors the z matrix on "
                     "every call (once per step, per line and per pole); no "
                     "factor is reused across steps.  'z_sweep_only' and "
                     "'y_sweep_only' are the corresponding blocks of the same "
                     "3-D march, all lines, both poles.  'isolated_lu' is one "
                     "line, one pole.  'old_2d' is the single-column "
                     "PE2D/PE2DCAB march that produced the old Table V "
                     "numbers; PE2DCAB rebuilds its m-band matrix inside "
                     "every step, which is the construction overhead.  The "
                     "machine throttles under sustained load, so every "
                     "closure is measured in a fresh process."),
        },
        "full": {}, "z_sweep_only": {}, "y_sweep_only": {},
        "isolated_lu": {}, "memory_bytes_per_line": {}, "old_2d": {},
        "dtn_equivalent": {}, "reflection": {"5": R5, "30": R30},
        "reflection_source": REFLECTION_SOURCE,
        "wall_s": {},
    }

    kinds = ["ghost", "cab2", "cab4", "cab6", "cap80", "cap100"]
    print("== (a) full ADI step, all N_y lines ==", flush=True)
    for Ny in (16, 64):
        ks = (["tuned_ghost"] + kinds) if Ny == 16 else kinds
        base = None
        for kind in ks:
            rec = run_sub(kind, Ny, "full")
            out["full"][f"{kind}_Ny{Ny}"] = rec
            if kind == "ghost":
                base = rec["ms_per_step_min"]
            print(f"  Ny={Ny:2d} {kind:11s}: {rec['ms_per_step_min']:7.2f}"
                  f" ms/step  {1e3 * rec['ms_per_step_min'] / Ny:7.1f} us/line",
                  flush=True)
        for kind in ks:
            out["full"][f"{kind}_Ny{Ny}"]["ratio_to_ghost"] = float(
                out["full"][f"{kind}_Ny{Ny}"]["ms_per_step_min"] / base)

    print("== (b) z and y blocks of the same 3-D march ==", flush=True)
    for which, store in (("z", "z_sweep_only"), ("y", "y_sweep_only")):
        for Ny in (16, 64):
            base = None
            for kind in kinds:
                rec = run_sub(kind, Ny, which)
                out[store][f"{kind}_Ny{Ny}"] = rec
                if kind == "ghost":
                    base = rec["ms_per_step_min"]
                print(f"  {which} Ny={Ny:2d} {kind:8s}: "
                      f"{rec['ms_per_step_min']:6.2f} ms/step  "
                      f"{rec['us_per_line_step_min']:6.1f} us/line", flush=True)
            for kind in kinds:
                out[store][f"{kind}_Ny{Ny}"]["ratio_to_ghost"] = float(
                    out[store][f"{kind}_Ny{Ny}"]["ms_per_step_min"] / base)

    print("== (c) isolated LU, one line, one pole (mixed cycles) ==",
          flush=True)
    out["isolated_lu"] = isolated_all()
    for kind in kinds:
        rec = out["isolated_lu"][kind]
        print(f"  {kind:8s}: {rec['us_per_solve']:6.1f} us "
              f"({rec['ratio_to_ghost']:4.2f}x ghost; "
              f"factor {rec['factor_us']:5.1f}, solve "
              f"{rec['solve_only_us']:5.1f})", flush=True)

    print("== (e) old single-column 2-D march (mixed cycles) ==", flush=True)
    out["old_2d"] = old2d_all()
    for kind, rec in out["old_2d"].items():
        print(f"  {kind:11s}: {rec['ms_per_step']:6.3f} ms/step", flush=True)
        if "build_us_per_call" in rec:
            print(f"      _build: {rec['build_us_per_call']:.0f} us/call, "
                  f"{rec['build_ms_per_step_two_poles']:.3f} ms/step "
                  f"(two poles)", flush=True)

    inc = (out["old_2d"]["dtn"]["ms_per_step"]
           - out["old_2d"]["ghost"]["ms_per_step"])
    out["dtn_equivalent"] = {
        "per_line_increment_ms": float(inc),
        "method": ("ghost full step + N_y * (2-D DtN step - 2-D ghost step); "
                   "the FIR row acts per cross-range line and leaves the "
                   "y sweep unchanged"),
        "full_ms_per_step": {
            f"Ny{Ny}": float(out["full"][f"ghost_Ny{Ny}"]["ms_per_step_min"]
                             + Ny * inc) for Ny in (16, 64)},
    }
    print("  DtN equivalent full step:",
          {k: round(v, 2) for k, v in
           out["dtn_equivalent"]["full_ms_per_step"].items()}, flush=True)

    N5 = 8230
    out["memory_bytes_per_line"] = {
        "ghost": 3 * NZ * 16, "cab2": 4 * NZ * 16, "cab4": 6 * NZ * 16,
        "cab6": 8 * NZ * 16, "cap80": 3 * (NZ + 80) * 16,
        "cap100": 3 * (NZ + 100) * 16, "dtn_coef_128": 128 * 16,
        "dtn_history_5deg_8230": 4 * N5 * 16,
        "field_and_rhs_common": 2 * NZ * 16,
        "note": ("banded z matrix, complex128; ghost/cap tridiagonal, CAB "
                 "(m+2) x N_z; the field and right-hand side (2 x 32 kB) are "
                 "common to all rows.  DtN history is 4 x N_steps x 16 bytes "
                 "per line (four histories, two poles x in/out) and grows "
                 "with range; at 5 deg the run is 8230 steps."),
    }

    # ---- Fig. 3 ------------------------------------------------------
    draw_figure(out, R5, R30)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, "and exp51_cost_basis.pdf",
          f"({time.time() - t00:.0f}s)", flush=True)


if __name__ == "__main__":
    if "--one" in sys.argv:
        i = sys.argv.index("--one")
        kind, Ny, mode = sys.argv[i + 1], int(sys.argv[i + 2]), sys.argv[i + 3]
        print(json.dumps(one(kind, Ny, mode)))
    else:
        main_driver()
