# -*- coding: utf-8 -*-
"""exp35 -- nonlocal (convolution) DtN versus the CAB: same beam, same grid.

This is the 2-D nonlocal benchmark.  A faithful reproduction of the
matrix-valued discrete transparent boundary conditions of Ehrhardt--Zisowsky
(split-step Pade) and Zebic-Le Hyaric (wide-angle) needs the p x p Z-transform
kernel for the two Pade factors; we did not reproduce it.  We implement instead
a *calibrated scalar equivalent* (pecore/dtn.py): a causal FIR of K=128 taps
fitted to the exact discrete DtN symbol on the range-frequency band excited by
the beam.  Its in-band symbol error is recorded, and its limitations are
stated: it becomes unstable for a wider beam at low elevation, which the full
matrix construction would not.

The benchmark uses the same 10 m-waist beam, 100 m domain, dz=0.05 m,
dx=0.125 m and angles 5-30 deg as the CAB measurement of exp9/exp31.  It
records the measured residual reflection, the wall time per run and per step,
and the memory of the boundary histories.  The cost scaling of a full-history
convolution is measured by padding the kernel to K=512 and K=2048 taps.

Output: ``data/exp35_dtn_benchmark.json`` and
``figures/exp35_dtn_comparison.png``."""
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.dtn import (build_kernel, symbol_error, exact_admittance,
                        PE2DDtN)

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(DAT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
DZ = 0.05
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ
Z0 = 50.0
WAIST = 10.0
ANGLES = [5, 10, 15, 20, 25, 30]
OUT = os.path.join(DAT, "exp35_dtn_benchmark.json")

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C4 = np.array([complex(a, b) for a, b in
               zip(next(r for r in DES if r["m"] == 4)["c_re"],
                   next(r for r in DES if r["m"] == 4)["c_im"])])
C6 = np.array([complex(a, b) for a, b in
               zip(next(r for r in DES if r["m"] == 6)["c_re"],
                   next(r for r in DES if r["m"] == 6)["c_im"])])


def nsteps_for(theta, waist=WAIST, z0=Z0):
    x_end = (ZMAX + 4.0 * waist - z0) / np.tan(np.deg2rad(theta))
    return int(round(x_end / DX))


def beam(theta, waist=WAIST, z0=Z0):
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((Z - z0) / waist) ** 2) * np.exp(1j * kz * Z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def run(kind, theta, hker=None, waist=WAIST, nsteps=None):
    nst = nsteps_for(theta, waist) if nsteps is None else nsteps
    u = beam(theta, waist)
    p0 = float(np.sum(np.abs(u) ** 2))
    t0 = time.time()
    if kind == "ghost":
        m = pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=K0)
        for _ in range(nst):
            u = m.step(u)
    elif kind == "cab4":
        m = PE2DCAB(K0, DZ, NZ, DX, C4)
        for _ in range(nst):
            u = m.step(u)
    elif kind == "cab6":
        m = PE2DCAB(K0, DZ, NZ, DX, C6)
        for _ in range(nst):
            u = m.step(u)
    elif kind == "dtn":
        m = PE2DDtN(K0, DZ, NZ, DX, hker)
        for _ in range(nst):
            u = m.step(u)
        mem_hist = (sum(len(h) for h in m.hist_in)
                    + sum(len(h) for h in m.hist_out)) * 16
    else:
        raise ValueError(kind)
    wall = time.time() - t0
    pr = float(np.sum(np.abs(u) ** 2) / p0)
    R = float(np.sqrt(max(pr, 0.0)))
    rec = {"kind": kind, "theta": theta, "nsteps": nst, "R_meas": R,
           "power_res": pr, "wall_s": wall,
           "ms_per_step": 1e3 * wall / nst}
    if kind == "dtn":
        rec["history_bytes_per_line"] = mem_hist
        rec["coef_bytes"] = 16 * len(hker)
    if kind == "ghost":
        rec["band_bytes_per_line"] = 3 * NZ * 16
    elif kind in ("cab4", "cab6"):
        rec["band_bytes_per_line"] = (C4.size + 2) * NZ * 16
    return rec


def timing_scaling():
    """Per-step cost of the convolution row versus the number of taps."""
    out = {}
    theta = 20.0
    nst = 400
    for K in (128, 512, 2048):
        hker = np.zeros(K, dtype=complex)
        hker[:128] = HKER
        u = beam(theta)
        m = PE2DDtN(K0, DZ, NZ, DX, hker)
        t0 = time.time()
        for _ in range(nst):
            u = m.step(u)
        wall = time.time() - t0
        out[str(K)] = {"nsteps": nst, "wall_s": wall,
                       "ms_per_step": 1e3 * wall / nst}
    return out


HKER = None

if __name__ == "__main__":
    t00 = time.time()
    K = 128
    HKER = build_kernel(K0, DZ, DX, K=K, om_lo=-0.5, om_hi=0.05, ridge=0.1)
    om_test = np.linspace(-0.5, 0.05, 2000)
    sym_err = symbol_error(K0, DZ, DX, HKER, om_test)
    # relative error at the carrier of each beam angle
    carr = {}
    for th in ANGLES:
        kz = K0 * np.sin(np.deg2rad(th))
        om = float(np.angle(np.exp(1j * 0)))
        from pecore.dtn import discrete_dispersion
        br = discrete_dispersion(K0, DZ, DX)
        # full-step dispersion at the beam's k_z
        z = np.exp(1j * kz * DZ)
        nu = K0 * DZ
        h = K0 * DX
        mu = (2 - z - 1 / z) / nu ** 2
        zeta = 1.0 + 0j
        for a, b in ((0.361803, 0.095492), (0.138197, 0.654508)):
            cL = b - 0.5j * h * a
            cR = b + 0.5j * h * a
            zeta *= (1 - cR * mu) / (1 - cL * mu)
        om0 = float(np.angle(zeta))
        Hfit = complex(np.sum(HKER * np.exp(-1j * om0 * np.arange(K))))
        Hex = exact_admittance(K0, DZ, DX, np.array([om0]))[0]
        carr[str(th)] = {"omega": om0,
                         "H_fit": [float(Hfit.real), float(Hfit.imag)],
                         "H_exact": [float(Hex.real), float(Hex.imag)],
                         "rel_err": float(abs(Hfit - Hex) / abs(Hex))}
    print("kernel: K=%d, |h|max=%.2f, symbol error on [-0.5,0.05]: %s"
          % (K, np.abs(HKER).max(), sym_err), flush=True)
    print("carrier errors:", {k: round(v["rel_err"], 5)
                              for k, v in carr.items()}, flush=True)

    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dx": DX, "dz": DZ, "Zmax_m": ZMAX,
        "Nz": NZ, "z0_m": Z0, "waist_m": WAIST, "angles_deg": ANGLES,
        "kernel": {"K": K, "omega_band": [-0.5, 0.05], "ridge": 0.1,
                   "max_abs_h": float(np.abs(HKER).max())},
        "note": ("calibrated scalar causal FIR equivalent of the discrete "
                 "DtN; not the matrix-valued EZ/ZL DTBC.  The fit band "
                 "covers the range frequencies excited by the beam; the "
                 "downgoing half is not represented."),
        "carrier_response": carr,
    }, "symbol_error": sym_err, "runs": {}, "timing_scaling": {},
        "wider_beam_control": {}, "wall_s": {}}
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    print("== beam benchmark ==", flush=True)
    for th in ANGLES:
        for kind in ("ghost", "cab4", "cab6", "dtn"):
            rec = run(kind, th, HKER)
            out["runs"][f"{kind}_{th}"] = rec
            print(f"  theta={th:2d} {kind:5s}: R={rec['R_meas']:.3e} "
                  f"({20*np.log10(max(rec['R_meas'], 1e-30)):6.1f} dB) "
                  f"{rec['ms_per_step']:.2f} ms/step", flush=True)
        with open(OUT, "w") as fh:
            json.dump(out, fh)

    # wider-beam control for the scalar DtN (limitation)
    print("== wider-beam control (waist 20 m) ==", flush=True)
    for th in (10, 20):
        rec = run("dtn", th, HKER, waist=20.0)
        out["wider_beam_control"][str(th)] = rec
        print(f"  theta={th} dtn waist=20: R={rec['R_meas']:.3e}", flush=True)

    out["timing_scaling"] = timing_scaling()
    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    # ---- figure -----------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
    th = np.array(ANGLES)
    for kind, col, lab in (("ghost", "0.5", "ghost row"),
                           ("cab4", "C0", "CAB $m=4$"),
                           ("cab6", "C1", "CAB $m=6$"),
                           ("dtn", "C3", "DtN (scalar FIR)")):
        R = np.array([out["runs"][f"{kind}_{t}"]["R_meas"] for t in ANGLES])
        a1.semilogy(th, R, "o-", color=col, ms=4, lw=1.0, label=lab)
    a1.set_xlabel(r"elevation $\theta$ (deg)")
    a1.set_ylabel(r"measured reflection $R$")
    a1.set_xticks(ANGLES)
    a1.grid(alpha=0.25, which="both")
    a1.legend(fontsize=6.2)
    a1.set_title("(a) same beam, same grid", fontsize=8)

    ks = ["ghost", "cab4", "cab6", "dtn"]
    labs = ["ghost", "CAB4", "CAB6", "DtN"]
    vals = [np.mean([out["runs"][f"{k}_{t}"]["ms_per_step"] for t in ANGLES])
            for k in ks]
    a2.bar(range(len(ks)), vals, color=["0.5", "C0", "C1", "C3"])
    a2.set_xticks(range(len(ks)))
    a2.set_xticklabels(labs, fontsize=7)
    a2.set_ylabel("ms per range step ($N_z=2000$)")
    a2.set_title("(b) average cost per step", fontsize=8)
    a2.grid(alpha=0.25, axis="y")
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp35_dtn_comparison.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT, "and", p, f"({time.time()-t00:.0f}s)")
