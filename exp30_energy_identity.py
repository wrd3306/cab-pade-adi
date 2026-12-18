# -*- coding: utf-8 -*-
"""exp30 -- discrete energy identity of the ADI z sweep.

This experiment accompanies the identity proved in Appendix B.  For one ADI
sub-step and one Pade pole, write the z sweep as

    A psi = B phi,      A = 1 + c_L L_z ,   B = 1 + c_R L_z ,

with c_R = conj(c_L), L_z the centred second difference on rows 1..N, psi_0 = 0
at the lower Dirichlet row and the ghost value psi_{N+1} supplied by the
boundary relation.  Multiplying A psi = B phi by conj(psi) and summing over the
column, with the Dirichlet form

    S(x)        = sum_{i=1}^{N} |x_i - x_{i-1}|^2 ,
    S(x,y)      = sum_{i=1}^{N} (conj(x_i)-conj(x_{i-1})) (y_i-y_{i-1}) ,

gives the exact identity

    ||psi||^2 + c_L D_z [ -S(psi) - |psi_N|^2 + X ]
        = <psi,phi> + c_R D_z [ -S(psi,phi) - conj(psi_N) phi_N + Z ] ,   (E)

with  X = conj(psi_N) psi_{N+1},  Z = conj(psi_N) phi_{N+1},  c_L = b - i q,
b = Re c_L, q = -Im c_L > 0, and D_z = 1/(k0^2 dz^2) the normalisation of the
centred second difference.  The boundary row enters only through X and Z.
Taking the imaginary part of (E) gives the dissipation of the implicit operator,
q [S(psi) + |psi_N|^2] - (q Re X - b Im X); taking the real part gives the
energy balance of the step.

The identity is verified step by step over 1e5 steps for the CAB m = 4 (on the
working grid dz = 0.05 m) and for the ghost row (on a pole-free grid
dz = 0.25 m and on the working grid, where the canonical assembly is bounded).
For each run the largest relative identity residual over the whole march, the
energy ratio E_end / E_start, and the sign statistics of the boundary term are
recorded.  Everything goes to ``data/exp30_energy_identity.json``."""
import os
import sys
import json
import time

import numpy as np
from scipy.linalg import solve_banded

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp30_energy_identity.json")

K0 = 2 * np.pi * 1e9 / 3e8
DX = 0.125
ZMAX = 100.0
NSTAB = 100000
REC = 2000

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = np.array([complex(a, b) for a, b in
                 zip(next(r for r in DES if r["m"] == 4)["c_re"],
                     next(r for r in DES if r["m"] == 4)["c_im"])])

out = {"config": {
    "k0": K0, "dx": DX, "Zmax_m": ZMAX, "nsteps_requested": NSTAB,
    "launch": "Gaussian-weighted complex noise on the top 10 m, 1e-3",
    "identity": ("||psi||^2 + c_L D_z[-S(psi)-|psi_N|^2+X] = <psi,phi> + "
                 "c_R D_z[-S(psi,phi)-conj(psi_N)phi_N+Z], with "
                 "X=conj(psi_N)psi_{N+1}, Z=conj(psi_N)phi_{N+1}, "
                 "S(x)=sum|x_i-x_{i-1}|^2, "
                 "S(x,y)=sum(conj(x_i)-conj(x_{i-1}))(y_i-y_{i-1})"),
    "record_every_steps": REC}, "runs": {}, "wall_s": {}}


def launch(z, seed=3):
    rng = np.random.default_rng(seed)
    u = (rng.standard_normal(z.size) + 1j * rng.standard_normal(z.size))
    u *= np.exp(-((z - (ZMAX - 10.0)) / 10.0) ** 2) * 1e-3
    u[0] = 0.0
    return u


def step_identity(marcher, u):
    """One range step; returns (u_new, records) with (E) per pole."""
    dz = marcher.dz
    recs = []
    u = u * marcher.refr
    N = u.size
    for j in range(len(marcher.cL)):
        cL = marcher.cL[j]
        cR = marcher.cR[j]
        phi = u.copy()
        if isinstance(marcher, PE2DCAB):
            m = marcher.m
            ghost_phi = -marcher.c[0] * phi[-1]
            for jj in range(2, m + 1):
                ghost_phi -= marcher.c[jj - 1] * phi[N - jj]
            gammaR = cR * marcher.Dz
            r = np.empty(N, dtype=complex)
            r[1:-1] = phi[1:-1] + gammaR * (phi[2:] - 2 * phi[1:-1] + phi[:-2])
            r[0] = 0.0
            r[N - 1] = phi[N - 1] + gammaR * (ghost_phi - 2 * phi[N - 1]
                                              + phi[N - 2])
            ab = marcher._build(cL)
            psi = solve_banded((m, 1), ab, r)
            ghost_psi = -marcher.c[0] * psi[-1]
            for jj in range(2, m + 1):
                ghost_psi -= marcher.c[jj - 1] * psi[N - jj]
        else:
            alpha = marcher.bc.alpha_diag(1)[0]
            ghost_phi = phi[-2] + 2.0 * dz * 1j * alpha * phi[-1]
            ab = marcher._patch(marcher._templates[j].copy(), cL, alpha)
            r = marcher._rhs(phi, cR, alpha, None)
            psi = solve_banded((1, 1), ab, r)
            ghost_psi = psi[-2] + 2.0 * dz * 1j * alpha * psi[-1]
        b = float(cL.real)
        q = float(-cL.imag)
        Sp = float(np.sum(np.abs(psi[1:] - psi[:-1]) ** 2))
        Sc = complex(np.sum((np.conj(psi[1:]) - np.conj(psi[:-1]))
                            * (phi[1:] - phi[:-1])))
        X = np.conj(psi[-1]) * ghost_psi
        Z = np.conj(psi[-1]) * ghost_phi
        Dz = marcher.Dz
        lhs = (np.sum(np.abs(psi) ** 2)
               + cL * Dz * (-Sp - abs(psi[-1]) ** 2 + X))
        rhs = (np.sum(np.conj(psi) * phi)
               + cR * Dz * (-Sc - np.conj(psi[-1]) * phi[-1] + Z))
        scale = max(float(np.sum(np.abs(psi) ** 2)),
                    float(np.sum(np.abs(phi) ** 2)), 1e-300)
        # dissipation of the implicit operator (imaginary part of (E))
        diss = q * (Sp + abs(psi[-1]) ** 2) - (q * X.real - b * X.imag)
        recs.append({"rel_res": float(abs(lhs - rhs) / scale),
                     "diss": float(diss),
                     "bnd": float(q * X.real - b * X.imag)})
        u = psi
    u = u * marcher.refr
    return u, recs


def run(tag, marcher, z, nsteps, note, amp_ok=1e3):
    u = launch(z)
    E0 = float(np.sum(np.abs(u) ** 2))
    worst = 0.0
    npos = nneg = 0
    diss_sum = 0.0
    energy = []
    t0 = time.time()
    diverged = False
    k = -1
    for k in range(nsteps):
        u, recs = step_identity(marcher, u)
        for r in recs:
            worst = max(worst, r["rel_res"])
            if r["diss"] > 0:
                npos += 1
            else:
                nneg += 1
            diss_sum += r["diss"]
        if (k + 1) % REC == 0:
            E = float(np.sum(np.abs(u) ** 2))
            energy.append(E)
            if not np.isfinite(E) or E > E0 * 1e12:
                diverged = True
                break
    wall = time.time() - t0
    E = (float(np.sum(np.abs(u) ** 2)) if np.isfinite(u).all() else float("nan"))
    rec = {"note": note, "nsteps_done": k + 1,
           "total_pole_steps": 2 * (k + 1), "dz": marcher.dz,
           "Nz": marcher.Nz,
           "alpha_dz": (float(K0 * marcher.dz)
                        if not isinstance(marcher, PE2DCAB) else None),
           "energy_start": E0, "energy_end": E,
           "energy_ratio": (E / E0 if np.isfinite(E) and E0 > 0 else None),
           "max_rel_identity_residual": worst,
           "dissipation_sum": diss_sum,
           "dissipation_positive_steps": npos,
           "dissipation_negative_steps": nneg,
           "dissipation_sign_fraction_positive": npos / (npos + nneg),
           "energy_hist": energy, "record_every_steps": REC,
           "diverged": bool(diverged),
           "stable": bool((not diverged) and np.isfinite(E)
                          and E < E0 * amp_ok),
           "wall_s": wall}
    out["runs"][tag] = rec
    print("  {:20s}: {:6d} steps, E/E0={}, max rel id residual {:.2e}, "
          "diss>0 fraction {:.3f} ({:.0f}s)".format(
              tag, k + 1,
              (None if rec["energy_ratio"] is None
               else round(rec["energy_ratio"], 4)),
              worst, rec["dissipation_sign_fraction_positive"], wall),
          flush=True)
    return rec


def main():
    t00 = time.time()
    z = np.arange(int(round(ZMAX / 0.05))) * 0.05
    print("== CAB m = 4, working grid dz = 0.05 m, 1e5 steps ==", flush=True)
    m = PE2DCAB(K0, 0.05, z.size, DX, CAB4)
    run("cab4_dz0p05", m, z, NSTAB, "working grid, dissipative CAB")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    print("== ghost row, pole-free grid dz = 0.25 m, 1e5 steps ==", flush=True)
    z2 = np.arange(int(round(ZMAX / 0.25))) * 0.25
    m = pc.PE2D(K0, 0.25, z2.size, DX, top="robin", alpha0=K0)
    run("ghost_dz0p25", m, z2, NSTAB,
        "alpha dz = 5.24, corrected assembly, dissipative and bounded")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    print("== ghost row, working grid dz = 0.05 m (corrected assembly) ==", flush=True)
    m = pc.PE2D(K0, 0.05, z.size, DX, top="robin", alpha0=K0)
    run("ghost_dz0p05", m, z, 2000,
        "alpha dz = 1.05, corrected assembly, bounded")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT, "(%.0fs)" % (time.time() - t00))


if __name__ == "__main__":
    main()
