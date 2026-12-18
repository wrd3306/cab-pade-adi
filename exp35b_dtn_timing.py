# -*- coding: utf-8 -*-
"""exp35b -- clean per-step timing of the DtN, CAB and ghost rows.

The reflection comparison of exp35 is repeated here only for timing.  All
conditions are run in one process on an otherwise idle machine, at theta =
20 deg (N=2000, dz=0.05 m), with a warm-up; the DtN is timed for K=128, 512
and 2048 taps so that the per-tap cost b and the base cost a of
t(K) = a + b K can be separated.  From these the cost of a full-history
convolution at the 5 deg run (8230 steps) is projected and compared with the
CAB and ghost rows.

Output: data/exp35b_dtn_timing.json.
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
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.dtn import build_kernel, PE2DDtN

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp35b_dtn_timing.json")
K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
DZ = 0.05
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C4 = np.array([complex(a, b) for a, b in
               zip(next(r for r in DES if r["m"] == 4)["c_re"],
                   next(r for r in DES if r["m"] == 4)["c_im"])])
C6 = np.array([complex(a, b) for a, b in
               zip(next(r for r in DES if r["m"] == 6)["c_re"],
                   next(r for r in DES if r["m"] == 6)["c_im"])])
HKER = build_kernel(K0, DZ, DX, K=128, om_lo=-0.5, om_hi=0.05, ridge=0.1)


def beam(theta, waist=10.0, z0=50.0):
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((Z - z0) / waist) ** 2) * np.exp(1j * kz * Z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def make(kind, K=128):
    if kind == "ghost":
        return pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=K0)
    if kind == "cab4":
        return PE2DCAB(K0, DZ, NZ, DX, C4)
    if kind == "cab6":
        return PE2DCAB(K0, DZ, NZ, DX, C6)
    if kind == "dtn":
        h = HKER
        if K > 128:
            h = np.zeros(K, dtype=complex)
            h[:128] = HKER
        return PE2DDtN(K0, DZ, NZ, DX, h)
    raise ValueError(kind)


def time_case(kind, theta=20.0, nsteps=400, K=128):
    u = beam(theta)
    m = make(kind, K)
    for _ in range(10):
        u = m.step(u)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        u = m.step(u)
    wall = time.perf_counter() - t0
    return {"kind": kind, "K": K, "theta": theta, "nsteps": nsteps,
            "wall_s": wall, "ms_per_step": 1e3 * wall / nsteps}


def time_taps(K, nsteps=4200, tail=1000):
    u = beam(20.0)
    h = np.zeros(K, dtype=complex)
    h[:128] = HKER
    m = PE2DDtN(K0, DZ, NZ, DX, h)
    for _ in range(10):
        u = m.step(u)
    t0 = time.perf_counter()
    for _ in range(nsteps - tail):
        u = m.step(u)
    t1 = time.perf_counter()
    for _ in range(tail):
        u = m.step(u)
    t2 = time.perf_counter()
    return {"K": K, "nsteps": nsteps, "tail_steps": tail,
            "ms_per_step_tail": 1e3 * (t2 - t1) / tail,
            "ms_per_step_total": 1e3 * (t2 - t0) / nsteps}


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX, "Nz": NZ,
        "note": ("theta=20 deg for the per-step comparison; K=128,512,2048 "
                 "for the tap scan, timed over the last 1000 of 4200 steps; "
                 "full-history projection uses t(K)=a+bK."),
    }, "per_step": {}, "taps": {}, "projection": {}, "memory": {}, "wall_s": {}}

    print("== per-step comparison at 20 deg ==", flush=True)
    for kind in ("ghost", "cab4", "cab6", "dtn"):
        r = time_case(kind)
        out["per_step"][kind] = r
        print(f"  {kind:5s}: {r['ms_per_step']:.3f} ms/step", flush=True)

    print("== tap scan ==", flush=True)
    for K in (128, 512, 2048):
        r = time_taps(K)
        out["taps"][str(K)] = r
        print(f"  K={K:4d}: {r['ms_per_step_tail']:.3f} ms/step (tail)", flush=True)

    # linear fit t = a + b K from the tail timings
    Ks = np.array([128, 512, 2048], float)
    ts = np.array([out["taps"][str(k)]["ms_per_step_tail"] for k in (128, 512, 2048)])
    b, a = np.polyfit(Ks, ts, 1)
    out["projection"] = {"a_ms": float(a), "b_ms_per_tap": float(b)}
    for theta, nst in ((5, 8230), (20, 1978), (30, 1247)):
        total = a * nst + 0.5 * b * nst * (nst + 1)
        out["projection"][f"theta{theta}_full_history_s"] = float(total / 1e3)
        out["projection"][f"theta{theta}_mean_ms_per_step"] = float(total / nst)
        out["projection"][f"theta{theta}_nsteps"] = nst
    print("projection:", {k: round(v, 3) if isinstance(v, float) else v
                          for k, v in out["projection"].items()}, flush=True)

    # memory for the 5 deg run and the alternatives (per cross-range line)
    n5 = 8230
    out["memory"] = {
        "dtn_history_5deg_bytes_per_line": 4 * n5 * 16,
        "dtn_coef_128_bytes": 128 * 16,
        "cab4_band_bytes_per_line": (4 + 2) * NZ * 16,
        "cab6_band_bytes_per_line": (6 + 2) * NZ * 16,
        "ghost_band_bytes_per_line": 3 * NZ * 16,
        "field_bytes_per_line": NZ * 16,
    }
    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, f"({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
