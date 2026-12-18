# -*- coding: utf-8 -*-
"""exp32 -- full-wave anchor repeated on the working grid (k0 dz = 1.0472).

The anchor of exp23 uses a ten-points-per-wavelength Helmholtz grid
(k0 dz = 0.628), while the working design grid is k0 dz = 1.0472 (six points
per wavelength).  This experiment repeats the same independent check on the
working grid, with the standard m = 4 design of the paper (band 5-30 deg).

The five-point Helmholtz stencil is more dispersive at six points per
wavelength; the dispersion is computed and reported together with the
interior comparison, so the residual test (which does not depend on the beam
angle) is the primary anchor at this grid.

Output: ``data/exp32_anchor_working_grid.json``.
"""
import os
import sys
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB, relation_reflection
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp32_anchor_working_grid.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05                       # 6 points per wavelength
DX = 0.05
H = 7.2
Z0 = 3.6
WAIST = 1.2
THETA = 10.0
XMAX = 42.0
PML_M = 3.0
SIGMAX_K0 = 1.0
NZ = int(round(H / DZ)) + 1
NSTEP = int(round(XMAX / DX))
SNAP_X = (1.8, 3.6, 5.4, 7.2, 9.0, 12.0)

DES = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]
R4 = next(r for r in DES if r["m"] == 4 and abs(r["dz"] - DZ) < 1e-12)
CAB4 = np.array([complex(a, b) for a, b in zip(R4["c_re"], R4["c_im"])])
BAND = (5.0, 30.0)


def aperture(z):
    kz = K0 * np.sin(np.deg2rad(THETA))
    return np.exp(-((z - Z0) / WAIST) ** 2) * np.exp(1j * kz * z)


def stretched(n, start, stop, kind):
    z = np.arange(n) * DZ
    sig = np.zeros(n)
    if kind in ("low", "both"):
        m = z < start
        sig[m] = SIGMAX_K0 * K0 * ((start - z[m]) / PML_M) ** 2
    if kind in ("high", "both"):
        m = z > stop
        sig[m] = SIGMAX_K0 * K0 * ((z[m] - stop) / PML_M) ** 2
    return 1.0 + 1j * sig / K0


def fdfd_helmholtz(verbose=True):
    NX = int(round((XMAX + PML_M) / DZ)) + 1
    NZf = int(round((H + PML_M) / DZ)) + 1
    x = np.arange(NX) * DZ
    z = np.arange(NZf) * DZ
    sx = stretched(NX, 0.0, XMAX, "high")
    sz = stretched(NZf, 0.0, H, "both")
    bx = 1.0 / (0.5 * (sx[:-1] + sx[1:])) ** 2
    bz = 1.0 / (0.5 * (sz[:-1] + sz[1:])) ** 2
    N = NX * NZf
    idx = lambda i, j: i * NZf + j
    rows, cols, vals = [], [], []
    ap = aperture(z).astype(complex)
    dirich = {}
    for j in range(NZf):
        dirich[idx(0, j)] = ap[j]
    for j in range(NZf):
        dirich[idx(NX - 1, j)] = 0.0
    for i in range(NX):
        dirich[idx(i, 0)] = 0.0
        dirich[idx(i, NZf - 1)] = 0.0
    for i in range(1, NX - 1):
        for j in range(1, NZf - 1):
            n = idx(i, j)
            if n in dirich:
                continue
            cp = (-(bx[i] + bx[i - 1]) / DZ ** 2
                  - (bz[j] + bz[j - 1]) / DZ ** 2 + K0 ** 2)
            rows.append(n); cols.append(n); vals.append(cp + 1j * 1e-30)
            rows.append(n); cols.append(idx(i + 1, j)); vals.append(bx[i] / DZ ** 2)
            rows.append(n); cols.append(idx(i - 1, j)); vals.append(bx[i - 1] / DZ ** 2)
            rows.append(n); cols.append(idx(i, j + 1)); vals.append(bz[j] / DZ ** 2)
            rows.append(n); cols.append(idx(i, j - 1)); vals.append(bz[j - 1] / DZ ** 2)
    for n, v in dirich.items():
        rows.append(n); cols.append(n); vals.append(1.0)
    A = sp.csc_matrix((vals, (rows, cols)), shape=(N, N), dtype=complex)
    b = np.zeros(N, dtype=complex)
    for n, v in dirich.items():
        b[n] = v
    if verbose:
        print(f"  FDFD grid {NX} x {NZf} = {N} unknowns, nnz={A.nnz}", flush=True)
    t0 = time.time()
    u = spla.spsolve(A, b, permc_spec="COLAMD")
    if verbose:
        print(f"  sparse solve: {time.time()-t0:.1f}s", flush=True)
    return u.reshape(NX, NZf), x, z, NX, NZf


def pe_run(kind, cab=None):
    if kind == "cab":
        m = PE2DCAB(K0, DZ, NZ, DX, cab)
    elif kind == "ghost":
        m = pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=K0)
    elif kind.startswith("cap"):
        m = PE2DStretched(K0, DZ, NZ, DX, ncap=int(kind[3:]), atten_neper=12.0)
    else:
        raise ValueError(kind)
    z = np.arange(NZ) * DZ
    u = aperture(z).astype(complex)
    if kind.startswith("cap"):
        u = np.concatenate([u, np.zeros(int(kind[3:]), dtype=complex)])
    u[0] = 0.0
    p0 = float(np.sum(np.abs(u[:NZ]) ** 2))
    snaps = {}
    for k in range(NSTEP):
        u = m.step(u)
        xk = (k + 1) * DX
        for xq in SNAP_X:
            if abs(xk - xq) < 1e-12:
                snaps[xq] = u[:NZ].copy()
    pres = float(np.sum(np.abs(u[:NZ]) ** 2) / p0)
    return snaps, pres


def db(field, peak):
    return 20.0 * np.log10(np.abs(field) / peak + 1e-30)


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "k0_dz": K0 * DZ,
        "points_per_wavelength": 2 * np.pi / (K0 * DZ),
        "H_m": H, "Nz": NZ, "z0_m": Z0, "waist_m": WAIST,
        "theta_deg": THETA, "range_m": XMAX, "nsteps": NSTEP,
        "pml_m": PML_M, "sigma_max_over_k0": SIGMAX_K0,
        "cab_band_deg": list(BAND), "cab_m": 4,
        "cab_design": "cab_grid_scaling.json, m=4, dz=0.05"},
        "design": {}, "comparison": {}, "residual": {},
        "fdfd_diagnostics": {}, "fdfd_dispersion": {}, "wall_s": {}}

    design_meta = {"m": 4, "maxR": float(R4["maxR"]),
                   "maxR_dB": float(R4["maxR_dB"]),
                   "c_re": [float(v) for v in R4["c_re"]],
                   "c_im": [float(v) for v in R4["c_im"]],
                   "R_at_theta": {
                       f"{t:g}": float(relation_reflection(
                           CAB4, np.array([K0 * DZ * np.sin(np.deg2rad(t))]))[0])
                       for t in (5, 10, 15, 20, 25, 30)}}
    out["design"] = design_meta
    print(f"  CAB design max|R| = {design_meta['maxR_dB']:.2f} dB; "
          f"R(10 deg) = {design_meta['R_at_theta']['10']:.3e}", flush=True)

    print("== full-wave FDFD Helmholtz with PML (working grid) ==", flush=True)
    t0 = time.time()
    u_fd, xf, zf, NX, NZf = fdfd_helmholtz()
    out["wall_s"]["fdfd"] = time.time() - t0

    nzp = NZ
    ip, jp = np.unravel_index(np.argmax(np.abs(u_fd[:, :nzp])),
                              u_fd[:, :nzp].shape)
    out["fdfd_diagnostics"] = {
        "max_abs_physical": float(np.max(np.abs(u_fd[:, :nzp]))),
        "argmax_x_m": float(xf[ip]), "argmax_z_m": float(zf[jp]),
        "max_abs_all": float(np.max(np.abs(u_fd))),
        "argmax_all_x_m": float(xf[np.argmax(np.max(np.abs(u_fd), axis=1))])}
    np.savez_compressed(os.path.join(DAT, "exp32_fdfd_field.npz"),
                        u=u_fd, x=xf, z=zf)

    kd_grid = K0 * DZ
    th = np.deg2rad(THETA)
    kx = kd_grid * np.cos(th)
    kz = kd_grid * np.sin(th)
    th_g = float(np.rad2deg(np.arctan2(np.sin(kz), np.sin(kx))))
    out["fdfd_dispersion"] = {
        "k0_dz": float(kd_grid), "theta_deg": THETA,
        "ray_angle_deg": th_g, "ray_angle_error_deg": th_g - THETA,
        "beam_displacement_m": {
            f"{x:g}": float(x * (np.tan(np.deg2rad(th_g)) - np.tan(th)))
            for x in SNAP_X}}
    print(f"  five-point stencil: k0 dz={kd_grid:.4f}, ray {th_g:.2f} deg "
          f"({th_g - THETA:+.2f} deg), displacement "
          f"{out['fdfd_dispersion']['beam_displacement_m']['12']:.3f} m at 12 m",
          flush=True)

    print("== PE marches ==", flush=True)
    runs = {}
    for kind in ("cab", "ghost", "cap20", "cap40"):
        t0 = time.time()
        snaps, pres = pe_run(kind, CAB4 if kind == "cab" else None)
        runs[kind] = {"snaps": snaps, "power_res": pres,
                      "R_res": float(np.sqrt(pres)),
                      "wall_s": time.time() - t0}
        print(f"  {kind:6s}: p_res={pres:.3e}  R_res={np.sqrt(pres):.3e} "
              f"({time.time()-t0:.1f}s)", flush=True)

    peak = float(np.max(np.abs(aperture(np.arange(NZ) * DZ))))
    zpe = np.arange(NZ) * DZ
    mask = (zpe > 0.30) & (zpe < H - 2.0 * DZ)
    out["mask"] = {"z_min_m": 0.30, "z_max_m": float(H - 2.0 * DZ),
                   "n_points": int(mask.sum())}
    comp = {}
    for xq in SNAP_X:
        i = int(round(xq / DZ))
        Lfd = db(u_fd[i, :NZ], peak)
        row = {}
        for kind, r in runs.items():
            L = db(r["snaps"][xq], peak)
            m2 = mask & (L > -40.0) & (Lfd > -40.0)
            row[f"rms_{kind}_vs_fdfd_dB"] = float(np.sqrt(np.mean(
                (L[m2] - Lfd[m2]) ** 2))) if m2.any() else float("nan")
            row[f"n_points_{kind}"] = int(m2.sum())
        comp[f"{xq:g}"] = row
        print(f"  x={xq:5.1f} m (n={row['n_points_cab']}): "
              f"CAB-FDFD={row['rms_cab_vs_fdfd_dB']:.3f} "
              f"ghost-FDFD={row['rms_ghost_vs_fdfd_dB']:.3f} "
              f"cap40-FDFD={row['rms_cap40_vs_fdfd_dB']:.3f}", flush=True)
    out["comparison"] = comp

    res = {}
    ix_end = int(round(XMAX / DZ))
    p_fd = float(np.sum(np.abs(u_fd[ix_end, :NZ]) ** 2) /
                 np.sum(np.abs(aperture(np.arange(NZ) * DZ)) ** 2))
    res["fdfd"] = {"power_res_physical": p_fd, "R_res": float(np.sqrt(p_fd)),
                   "x_m": float(xf[ix_end])}
    for kind, r in runs.items():
        res[kind] = {"power_res": r["power_res"], "R_res": r["R_res"]}
    res["cab_predicted_R"] = out["design"]["R_at_theta"]["10"]
    res["ghost_R_disc"] = float(abs(
        (np.sin(K0 * np.sin(np.deg2rad(THETA)) * DZ) - K0 * DZ) /
        (np.sin(K0 * np.sin(np.deg2rad(THETA)) * DZ) + K0 * DZ)))
    out["residual"] = res
    print("\n== residual energy inside the domain after the beam exits ==")
    for k, v in res.items():
        if isinstance(v, dict) and "R_res" in v:
            print(f"  {k:10s}: sqrt(p_res) = {v['R_res']:.3e}")
    print(f"  CAB algebraic R(10 deg) = {res['cab_predicted_R']:.3e}; "
          f"ghost R_disc = {res['ghost_R_disc']:.3e}")

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fjson:
        json.dump(out, fjson, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
