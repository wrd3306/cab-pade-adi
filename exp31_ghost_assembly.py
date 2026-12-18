# -*- coding: utf-8 -*-
"""exp31 -- the first-order ghost row: assembly, reflection, and stability.

Motivation
----------
The first-order row

    psi_{N+1} = psi_{N-1} + 2 i dz alpha psi_N

is the m = 2 member of the m-row relation.  The banded matrix keeps the
interior coupling A[N-2,N-1] = off; the zeroed-coupling storage sets
``ab[0,-1]``, which in ``scipy.linalg.solve_banded`` storage is exactly
A[N-2,N-1].  That decouples the top row from the row below and makes the row
unstable on the grids of the resolved problem.  This experiment documents the
canonical assembly and the resulting stability:

 1. dense matrix: the canonical banded matrix equals the dense matrix assembled
    from the relation; the zeroed-coupling storage differs in exactly one entry;
 2. reflection: the canonical row marched on the exp9 beam reproduces
    R_disc = |sin(kz dz) - alpha dz| / |sin(kz dz) + alpha dz| and the
    residual power falls to R_disc^2;
 3. spectrum: the full-step z operator has |eigenvalue| < 1 on every grid
    tested for the canonical row; the zeroed-coupling storage has an eigenvalue
    above one at dz = 0.03, 0.05 and 0.10 (alpha dz = 0.63, 1.05, 2.09) and not
    at 0.20;
 4. long run: a 30 deg plane wave stays O(1) for 100 steps at every dz with the
    canonical row.

Output: ``data/exp31_ghost_assembly.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB, relation_reflection

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp31_ghost_assembly.json")

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
ZMAX = 300.0
THETA = 30.0
DZS = [0.02, 0.03, 0.04, 0.05, 0.08, 0.10, 0.25]
NSTEP = 100
PADE = ((0.361803, 0.095492), (0.138197, 0.654508))


def build_dense(dz, N, alpha, cL, legacy=False):
    """Dense A = I + cL D for the m=2 ghost row (D in units of 1/dz^2)."""
    off = cL / (K0 * K0 * dz * dz)
    A = np.zeros((N, N), dtype=complex)
    for i in range(1, N - 1):
        A[i, i] = 1.0 - 2.0 * off
        A[i, i - 1] = off
        A[i, i + 1] = off
    A[0, 0] = 1.0
    # row 1 is decoupled from the Dirichlet ground row (psi_0 = 0); the
    # coupling multiplies a zero and is set to zero in the banded matchers
    A[1, 0] = 0.0
    iN = N - 1
    A[iN, iN] = 1.0 + (-2.0 + 2j * dz * alpha) * off
    A[iN, iN - 1] = 2.0 * off
    if legacy:
        A[iN - 1, iN] = 0.0
    return A


def build_B(dz, N, cR, alpha):
    off = cR / (K0 * K0 * dz * dz)
    B = np.zeros((N, N), dtype=complex)
    for i in range(1, N - 1):
        B[i, i] = 1.0 - 2.0 * off
        B[i, i - 1] = off
        B[i, i + 1] = off
    B[N - 1, N - 2] = 2.0 * off
    B[N - 1, N - 1] = 1.0 + (-2.0 + 2j * dz * alpha) * off
    return B


def step_spectrum(dz, alpha, dx, legacy):
    """max |eigenvalue| of one full two-pole range step."""
    N = int(round(20.0 / dz))
    T = np.eye(N, dtype=complex)
    h = K0 * dx
    for a, b in zip(*PADE):
        cL = b - 0.5j * h * a
        cR = b + 0.5j * h * a
        A = build_dense(dz, N, alpha, cL, legacy=legacy)
        B = build_B(dz, N, cR, alpha)
        T = np.linalg.solve(A, B @ T)
    ev = np.linalg.eigvals(T)
    return float(np.max(np.abs(ev)))


def reflection(dz, angles, legacy):
    """Residual-power reflection of the exp9 beam, per angle."""
    nz = int(round(100.0 / dz))
    z = np.arange(nz) * dz
    z0, waist = 50.0, 10.0
    out = {}
    for th in angles:
        x_end = (100.0 + 4.0 * waist - z0) / np.tan(np.deg2rad(th))
        nsteps = int(round(x_end / DX))
        kz = K0 * np.sin(np.deg2rad(th))
        u = (np.exp(-((z - z0) / waist) ** 2)
             * np.exp(1j * kz * z)).astype(complex)
        m = pc.PE2D(K0, dz, nz, DX, top="robin", alpha0=K0,
                    legacy_ghost=legacy)
        u = m.apply_lower(u)
        p0 = float(np.sum(np.abs(u) ** 2))
        ok = True
        for _ in range(nsteps):
            u = m.step(u)
            if not np.isfinite(u).all():
                ok = False
                break
        if not ok:
            out[f"{th:g}"] = {"R_meas": None, "R_disc": None,
                              "power_ratio": None, "stable": False}
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            pr = float(np.sum(np.abs(u) ** 2) / p0)
        out[f"{th:g}"] = {
            "R_meas": float(np.sqrt(pr)),
            "R_disc": float(relation_reflection(
                np.array([-2j * K0 * dz, -1.0]),
                np.array([K0 * np.sin(np.deg2rad(th)) * dz]))[0]),
            "power_ratio": pr, "stable": True}
    return out


def main():
    t0 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "alpha": K0, "dx": DX,
        "theta_deg": THETA, "nsteps": NSTEP, "zmax": ZMAX,
        "dz_list": DZS,
        "note": ("alpha = k0; the canonical assembly keeps A[N-2,N-1]=off. "
                 "legacy_ghost=True reproduces the zeroed-coupling storage that "
                 "zeroed that entry.")},
        "assembly": {}, "reflection": {}, "spectrum": {},
        "stability": {}, "wall_s": {}}

    # ---- 1. dense assembly ------------------------------------------------
    Nasm = 40
    for dz in (0.05, 0.10):
        alpha = K0
        h = K0 * DX
        a, b = PADE[0][0], PADE[1][0]
        cL = b - 0.5j * h * a
        A_ref = build_dense(dz, Nasm, alpha, cL, legacy=False)
        m_cor = pc.PE2D(K0, dz, Nasm, DX, top="robin", alpha0=alpha)
        ab_cor = m_cor._patch(m_cor._template(cL).copy(), cL, alpha)
        m_leg = pc.PE2D(K0, dz, Nasm, DX, top="robin", alpha0=alpha,
                        legacy_ghost=True)
        ab_leg = m_leg._patch(m_leg._template(cL).copy(), cL, alpha)

        def band_to_dense(ab):
            A = np.zeros((Nasm, Nasm), dtype=complex)
            for j in range(Nasm):
                for i in range(max(0, j - 1), min(Nasm, j + 2)):
                    A[i, j] = ab[1 + i - j, j]
            return A
        Ac = band_to_dense(ab_cor)
        Al = band_to_dense(ab_leg)
        off = cL / (K0 * K0 * dz * dz)
        out["assembly"][f"dz{dz:g}"] = {
            "correct_vs_relation": float(np.max(np.abs(Ac - A_ref))),
            "legacy_vs_relation": float(np.max(np.abs(Al - A_ref))),
            "legacy_diff_entry": "A[N-2,N-1]",
            "legacy_diff_value": float(np.max(np.abs(Al - Ac))),
            "off_value": float(abs(off))}
        print(f"assembly dz={dz}: corrected {np.max(np.abs(Ac-A_ref)):.2e}, "
              f"legacy {np.max(np.abs(Al-A_ref)):.2e}", flush=True)

    # ---- 2. reflection ----------------------------------------------------
    angles = [5, 10, 15, 20, 25, 30]
    out["reflection"]["corrected"] = reflection(0.05, angles, False)
    out["reflection"]["legacy"] = reflection(0.05, angles, True)
    for k, v in out["reflection"]["corrected"].items():
        print(f"reflection {k:>2s} deg: R_meas={v['R_meas']:.4f} "
              f"R_disc={v['R_disc']:.4f}", flush=True)

    # ---- 3. spectrum ------------------------------------------------------
    for dz in (0.03, 0.05, 0.10, 0.20):
        out["spectrum"][f"dz{dz:g}"] = {
            "alpha_dz": float(K0 * dz),
            "corrected_dx0p125": step_spectrum(dz, K0, 0.125, False),
            "legacy_dx0p125": step_spectrum(dz, K0, 0.125, True),
            "corrected_dx5": step_spectrum(dz, K0, 5.0, False),
            "legacy_dx5": step_spectrum(dz, K0, 5.0, True)}
        s = out["spectrum"][f"dz{dz:g}"]
        print(f"spectrum dz={dz:4.2f}: corrected "
              f"{s['corrected_dx0p125']:.9f}/{s['corrected_dx5']:.9f}, "
              f"legacy {s['legacy_dx0p125']:.6f}/{s['legacy_dx5']:.6f} "
              "(dx=0.125/5)", flush=True)

    # ---- 4. 100-step plane-wave stability ---------------------------------
    kz = K0 * np.sin(np.deg2rad(THETA))
    for dz in DZS:
        nz = int(round(ZMAX / dz))
        z = np.arange(nz) * dz
        u0 = np.exp(1j * kz * z).astype(complex)
        u0[0] = 0.0
        row = {"alpha_dz": float(K0 * dz)}
        for tag, leg in (("corrected", False), ("legacy", True)):
            g = pc.PE2D(K0, dz, nz, DX, top="robin", alpha0=K0,
                        legacy_ghost=leg)
            u = u0.copy()
            for _ in range(NSTEP):
                u = g.step(u)
            row[f"max_abs_u_{tag}"] = float(np.max(np.abs(u)))
        out["stability"][f"dz{dz:g}"] = row
        print(f"stability dz={dz:4.2f} alpha dz={K0*dz:4.2f}: corrected "
              f"{row['max_abs_u_corrected']:.3e}, legacy "
              f"{row['max_abs_u_legacy']:.3e}", flush=True)

    out["wall_s"]["total"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
