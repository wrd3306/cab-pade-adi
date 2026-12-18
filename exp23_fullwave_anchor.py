# -*- coding: utf-8 -*-
"""exp23 -- independent full-wave anchor for the compact absorbing boundary.

Every quantitative error quoted in the paper is referenced to the group's own
split-step Fourier (SSFT) march or to a taller run of the same code.  This
experiment produces a reference that does not share a single line with the
parabolic-equation solver:

  * a 2-D finite-difference Helmholtz solver on a 10-points-per-wavelength
    grid, with a complex-coordinate (PML) absorber on the top, bottom and
    downstream sides and a Dirichlet aperture on the upstream side.  The
    sparse complex system is solved directly.
  * the same initial aperture is marched with the finite-difference ADI-PE
    closed by (i) the m = 4 CAB, (ii) the first-order ghost row, (iii) a
    20-row stretched cap, (iv) a 40-row stretched cap.
  * the two solutions are compared in the interior (away from the upper
    boundary) in dB, and the residual energy left after the beam has crossed
    the top boundary measures the *absolute* absorption of each row against a
    reference that knows nothing about the PE.

Geometry: homogeneous medium (n = 1), 1 GHz, lambda = 0.3 m, dz = lambda/10,
beam waist 4 lambda = 1.2 m launched at 20 deg from z0 = 12 lambda = 3.6 m,
domain height 24 lambda = 7.2 m.  The beam crosses the top after 9.9 m and
has left after 23 m; the march runs to 42 m to leave a clean residual window.
The FDFD grid is 1501 x 341 cells (511 841 unknowns).

Output: ``data/exp23_fullwave_anchor.json``."""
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
from pecore.cab import PE2DCAB, relation_reflection, coeffs_from_roots
from pecore.cap import PE2DStretched
from scipy.optimize import minimize

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp23_fullwave_anchor.json")

# ---------------------------------------------------------------- geometry
K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.03                       # lambda/10
DX = 0.03                       # PE range step
H = 7.2                         # physical height [m] = 24 lambda
Z0 = 3.6                        # beam centre [m] = 12 lambda
WAIST = 1.2                     # 4 lambda
THETA = 20.0                    # elevation [deg]
XMAX = 42.0                     # march length [m] = 80 lambda
PML_M = 3.0                     # PML thickness [m] = 100 cells
SIGMAX_K0 = 1.0                 # PML strength (sigma_max / k0)
NZ = int(round(H / DZ)) + 1     # PE rows, z = 0 .. H
NSTEP = int(round(XMAX / DX))

# ---------------------------------------------------------------- CAB design
NU = K0 * DZ
BAND = (10.0, 30.0)
DELTA = 1e-3


def kd_design(theta_deg):
    return NU * np.sin(np.deg2rad(theta_deg))


def _cost(x, m, p):
    c = coeffs_from_roots(x[:m], x[m:])
    th = np.linspace(BAND[0], BAND[1], 301)
    r = relation_reflection(c, kd_design(th))
    return float(np.mean(r ** p) ** (1.0 / p))


def design_cab(m=4, nstart=12, seed=3):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(nstart):
        x = np.r_[rng.uniform(0.85, 1 - DELTA, m),
                  np.radians(np.sort(rng.uniform(3.0, 34.0, m)))]
        bnds = [(0.0, 1 - DELTA)] * m + [(-np.pi, np.pi)] * m
        for p in (8.0, 16.0, 32.0):
            res = minimize(lambda xx, p=p: _cost(xx, m, p), x, method="SLSQP",
                           bounds=bnds, options={"maxiter": 300, "ftol": 1e-12})
            if np.isfinite(res.fun):
                x = res.x
        c = coeffs_from_roots(x[:m], x[m:])
        f = float(np.max(relation_reflection(c, kd_design(
            np.linspace(BAND[0], BAND[1], 2001)))))
        if best is None or f < best[0]:
            best = (f, c)
    return best[1], best[0]


def aperture(z):
    kz = K0 * np.sin(np.deg2rad(THETA))
    return np.exp(-((z - Z0) / WAIST) ** 2) * np.exp(1j * kz * z)


# ---------------------------------------------------------------- FDFD
def stretched(n, start, stop, kind):
    """Complex stretch s(z)=1+i sigma/k0 on a 1-D grid.

    ``kind`` = 'low' (absorbing for z<start), 'high' (z>stop) or 'both'.
    """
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
    """Direct sparse solution of the 2-D Helmholtz equation with PML."""
    NX = int(round((XMAX + PML_M) / DZ)) + 1
    NZf = int(round((H + PML_M) / DZ)) + 1
    x = np.arange(NX) * DZ
    z = np.arange(NZf) * DZ
    sx = stretched(NX, 0.0, XMAX, "high")
    sz = stretched(NZf, 0.0, H, "both")
    # midpoint values of the stretch (b = 1/s^2 at i+1/2)
    bx = np.empty(NX - 1, dtype=complex)
    bx[:] = 1.0 / (0.5 * (sx[:-1] + sx[1:])) ** 2
    bz = np.empty(NZf - 1, dtype=complex)
    bz[:] = 1.0 / (0.5 * (sz[:-1] + sz[1:])) ** 2

    N = NX * NZf
    idx = lambda i, j: i * NZf + j
    rows, cols, vals = [], [], []
    ap = aperture(z).astype(complex)
    # Dirichlet rows: x=0 aperture; x=NX-1 zero; z=0 PEC zero; z=NZf-1 zero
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
            cp = -(bx[i] + bx[i - 1]) / DZ ** 2 \
                 - (bz[j] + bz[j - 1]) / DZ ** 2 + K0 ** 2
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
        print(f"  FDFD grid {NX} x {NZf} = {N} unknowns, nnz={A.nnz}",
              flush=True)
    t0 = time.time()
    u = spla.spsolve(A, b, permc_spec="COLAMD")
    if verbose:
        print(f"  sparse solve: {time.time()-t0:.1f}s", flush=True)
    return u.reshape(NX, NZf), x, z, NX, NZf


# ---------------------------------------------------------------- PE runs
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


def ssft_run():
    """Exact one-way (angular-spectrum) march for the same aperture."""
    Nz = NZ
    m = pc.SSFT(K0, DZ, Nz, DX, n2=np.ones(Nz), ntaper=60)
    u = aperture(np.arange(Nz) * DZ).astype(complex)
    u[0] = 0.0
    snaps = {}
    for k in range(NSTEP):
        u = m.step(u)
        xk = (k + 1) * DX
        for xq in SNAP_X:
            if abs(xk - xq) < 1e-12:
                snaps[xq] = u.copy()
    return snaps, float(np.sum(np.abs(u) ** 2) / np.sum(np.abs(
        aperture(np.arange(Nz) * DZ)) ** 2))


def db(field, peak):
    return 20.0 * np.log10(np.abs(field) / peak + 1e-30)


SNAP_X = (1.8, 3.6, 5.4, 7.2, 9.0, 12.0, 24.0)


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "H_m": H, "Nz": NZ,
        "z0_m": Z0, "waist_m": WAIST, "theta_deg": THETA, "range_m": XMAX,
        "nsteps": NSTEP, "pml_m": PML_M, "sigma_max_over_k0": SIGMAX_K0,
        "nu": NU, "cab_band_deg": list(BAND), "cab_m": 4},
        "design": {}, "comparison": {}, "residual": {}, "wall_s": {}}

    print("== CAB design on the full-wave grid ==", flush=True)
    cab, f = design_cab(4)
    out["design"] = {
        "m": 4, "maxR": float(f),
        "maxR_dB": float(20 * np.log10(f)),
        "c_re": [float(v.real) for v in cab],
        "c_im": [float(v.imag) for v in cab],
        "R_at_theta": {f"{t:g}": float(relation_reflection(
            cab, np.array([kd_design(t)]))[0]) for t in (10, 15, 20, 25, 30)},
        "nu": NU}
    print(f"  max|R| = {20*np.log10(f):.2f} dB over {BAND[0]}-{BAND[1]} deg, "
          f"R(20 deg) = {out['design']['R_at_theta']['20']:.3e}", flush=True)

    # ---- full wave ------------------------------------------------------
    print("== full-wave FDFD Helmholtz with PML ==", flush=True)
    t0 = time.time()
    u_fd, xf, zf, NX, NZf = fdfd_helmholtz()
    out["wall_s"]["fdfd"] = time.time() - t0
    # ---- diagnostics: where does the full-wave solution live? -----------
    nzp = NZ
    ip, jp = np.unravel_index(np.argmax(np.abs(u_fd[:, :nzp])),
                              u_fd[:, :nzp].shape)
    diag = {"max_abs_physical": float(np.max(np.abs(u_fd[:, :nzp]))),
            "argmax_x_m": float(xf[ip]), "argmax_z_m": float(zf[jp]),
            "max_abs_all": float(np.max(np.abs(u_fd))),
            "argmax_all_x_m": float(xf[np.argmax(np.max(np.abs(u_fd), axis=1))])}
    bands = {}
    for lo, hi in ((0.0, 6.0), (6.0, 7.2), (7.2, 8.2), (8.2, 10.21)):
        m = (zf >= lo) & (zf < hi)
        bands[f"{lo:g}-{hi:g}"] = float(np.sum(np.abs(u_fd[:, m]) ** 2)
                                        / np.sum(np.abs(u_fd[:, :nzp]) ** 2))
    diag["power_fraction_by_z"] = bands
    # max of the field along x, in the physical region only
    diag["max_per_x_first_last"] = [
        float(np.max(np.abs(u_fd[i, :nzp]))) for i in (0, 60, 180, 400, 800)]
    out["fdfd_diagnostics"] = diag
    print("  diagnostics: max|u| physical = %.3e at (x=%.1f, z=%.1f), "
          "all = %.3e" % (diag["max_abs_physical"], diag["argmax_x_m"],
                          diag["argmax_z_m"], diag["max_abs_all"]), flush=True)
    print("  power by z band: " + ", ".join(
        f"{k}: {v:.2e}" for k, v in bands.items()), flush=True)
    np.savez_compressed(os.path.join(DAT, "exp23_fdfd_field.npz"),
                        u=u_fd, x=xf, z=zf)
    # ---- dispersion of the 5-point stencil at this grid ---------------
    kd_grid = K0 * DZ
    th = np.deg2rad(THETA)
    kx = kd_grid * np.cos(th)
    kz = kd_grid * np.sin(th)
    th_g = float(np.rad2deg(np.arctan2(np.sin(kz), np.sin(kx))))
    disp = {"k0_dz": float(kd_grid), "theta_deg": THETA,
            "ray_angle_deg": th_g,
            "ray_angle_error_deg": th_g - THETA,
            "beam_displacement_m": {
                f"{x:g}": float(x * (np.tan(np.deg2rad(th_g))
                                     - np.tan(th)))
                for x in (1.8, 3.6, 5.4, 7.2, 9.0, 12.0)}}
    out["fdfd_dispersion"] = disp
    print("  five-point stencil: k0 dz=%.3f, ray %.2f deg (%.2f deg high), "
          "displacement %.3f m at 12 m"
          % (kd_grid, th_g, th_g - THETA,
             disp["beam_displacement_m"]["12"]), flush=True)
    # PE z nodes are a subset of the FDFD z nodes (same DZ, both from z=0)
    print("== PE marches ==", flush=True)
    runs = {}
    for kind in ("cab", "ghost", "cap20", "cap40"):
        t0 = time.time()
        snaps, pres = pe_run(kind, cab if kind == "cab" else None)
        runs[kind] = {"snaps": snaps, "power_res": pres,
                      "R_res": float(np.sqrt(pres)), "wall_s": time.time() - t0}
        print(f"  {kind:6s}: p_res={pres:.3e}  R_res={np.sqrt(pres):.3e}"
              f"  ({time.time()-t0:.1f}s)", flush=True)
    # the single-domain SSFT cannot serve as the anchor here: with a domain
    # only 24 wavelengths tall its taper is a poor absorber at 20 deg, so it
    # is not used.  The FDFD solution is the reference.

    # ---- comparison in the interior -------------------------------------
    # normalize both fields by the launch peak (max |aperture|)
    peak = float(np.max(np.abs(aperture(np.arange(NZ) * DZ))))
    zpe = np.arange(NZ) * DZ
    # mask: away from the lower boundary and from the upper boundary
    mask = (zpe > 0.30) & (zpe < H - 2.0 * DZ)
    out["mask"] = {"z_min_m": 0.30, "z_max_m": float(H - 2 * DZ),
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
              f"CAB-FDFD={row['rms_cab_vs_fdfd_dB']:.3f}"
              f"  ghost-FDFD={row['rms_ghost_vs_fdfd_dB']:.3f}"
              f"  cap20-FDFD={row['rms_cap20_vs_fdfd_dB']:.3f}", flush=True)
    out["comparison"] = comp

    # ---- residual energy: absolute absorption versus the full wave ------
    res = {}
    # the PE residual is the field at the final range, so the full-wave
    # residual must be taken on the same cross-section, not summed over x
    ix_end = int(round(XMAX / DZ))
    p_fd = float(np.sum(np.abs(u_fd[ix_end, :NZ]) ** 2) /
                 np.sum(np.abs(aperture(np.arange(NZ) * DZ)) ** 2))
    res["fdfd"] = {"power_res_physical": p_fd, "R_res": float(np.sqrt(p_fd)),
                   "x_m": float(xf[ix_end])}
    for kind, r in runs.items():
        res[kind] = {"power_res": r["power_res"], "R_res": r["R_res"]}
    res["cab_predicted_R"] = out["design"]["R_at_theta"]["20"]
    out["residual"] = res
    print("\n== residual energy inside the domain after the beam exits ==")
    for k, v in res.items():
        if isinstance(v, dict) and "R_res" in v:
            print(f"  {k:10s}: sqrt(p_res) = {v['R_res']:.3e}")
    print(f"  CAB algebraic R(20 deg) = {out['design']['R_at_theta']['20']:.3e}")

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fjson:
        json.dump(out, fjson, indent=1)
    print(f"\nwrote {OUT}  ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
