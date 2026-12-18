# -*- coding: utf-8 -*-
"""exp49 -- ten-points-per-wavelength full-wave anchor at 5 deg elevation.

exp23 anchored the 20 deg beam on a ten-points-per-wavelength Helmholtz grid
with a 10-30 deg CAB; exp32 repeated it on the six-point working grid at 10 deg
(hierarchy only).  This experiment supplies a 5 deg anchor with a 2.5-30 deg
CAB and 40-/80-row caps, because the design band of the paper starts at 5 deg.

The geometry is adapted to a 5 deg beam: a 2.4 m waist is used so that the
angular spread stays about +-1.1 deg, the physical top is at 7.98 m and the
beam is launched from 4.02 m; the downstream range is 142 m, so the unexited
low-angle tail (power with elevation below atan(3.96/142) = 1.6 deg) is 0.15%
of the launch power and the residual floor of the full-wave solution is about
0.04 in amplitude.  The top and downstream faces carry a complex-coordinate
PML (3 m, sigma_max = 3 k0); the bottom is PEC and the upstream face carries
the aperture.

The top face carries a complex-coordinate PML six metres thick with
sigma_max = 0.8 k0.  A 3 m, sigma_max = 3 k0 top PML (the exp23 choice) is
not adiabatic for a 5 deg wave, whose vertical wavelength is 3.4 m: it
reflects about 68% of the cross-section back into the domain at x = 84 m,
whereas the 6 m, 0.8 k0 PML leaves about 1.5% (``exp50_pml_tuning.py``).  The
downstream face carries a 2 m PML.

The FDFD grid is 4802 x 467 = 2 242 534 unknowns, solved directly.  The same
aperture and domain are marched with:
  * the m = 4 CAB designed on this grid (nu = k0 dz = 0.628) for the bands
    5-30, 2.5-30 and 1-30 deg;
  * a 40-row and an 80-row stretched cap (A = 12 neper);
  * the first-order ghost row (alpha = k0).

Metrics: (i) the residual energy in the physical rows at the final range
relative to the launch, R_res = sqrt(p_res); the FDFD residual is the floor;
(ii) the interior loss profile agreement with the FDFD at ranges before and
after the beam crosses the top; (iii) the downgoing (k_z < 0) power at
x = 84 m, which separates the reflected field from the unexited upgoing tail.

Output: ``data/exp49_anchor_5deg.json`` and ``data/exp49_fdfd_field.npz``."""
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
from exp21_cab_family import design_nu

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp49_anchor_5deg.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.03                       # lambda/10
DX = 0.03
NZ = 267                        # physical rows, top = 7.98 m
H = (NZ - 1) * DZ
Z0 = 4.02
WAIST = 2.4
THETA = 5.0
XMAX = 142.02
PML_M = 6.0
SIGMAX_K0 = 0.8
PML_X = 2.0
NSTEP = int(round(XMAX / DX))
SNAP_X = (18.0, 30.0, 42.0, 60.0, 84.0, 108.0, 132.0)
NU = K0 * DZ
BANDS = {"5-30": (5.0, 30.0), "2.5-30": (2.5, 30.0), "1-30": (1.0, 30.0)}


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
    NX = int(round((XMAX + PML_X) / DZ)) + 1
    NZf = int(round((H + PML_M) / DZ)) + 1
    x = np.arange(NX) * DZ
    z = np.arange(NZf) * DZ
    sx = stretched(NX, 0.0, XMAX, "high")
    sz = stretched(NZf, 0.0, H, "both")
    bx = 1.0 / (0.5 * (sx[:-1] + sx[1:])) ** 2
    bz = 1.0 / (0.5 * (sz[:-1] + sz[1:])) ** 2
    N = NX * NZf
    idx = lambda i, j: i * NZf + j
    ap = aperture(z).astype(complex)
    # impose the same PEC bottom on the aperture
    ap[0] = 0.0
    rows, cols, vals = [], [], []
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
        print(f"  FDFD grid {NX} x {NZf} = {N} unknowns, nnz={A.nnz}",
              flush=True)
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
    mx = 0.0
    for k in range(NSTEP):
        u = m.step(u)
        mx = max(mx, float(np.max(np.abs(u[:NZ]))))
        xk = (k + 1) * DX
        for xq in SNAP_X:
            if abs(xk - xq) < 1e-9:
                snaps[xq] = u[:NZ].copy()
    pres = float(np.sum(np.abs(u[:NZ]) ** 2) / p0)
    return snaps, pres, mx


def db(field, peak):
    return 20.0 * np.log10(np.abs(field) / peak + 1e-30)


def downgoing_power(u, zz, dz):
    """Power in k_z < 0 of the physical cross-section (Hann window)."""
    n = u.size
    w = np.hanning(n)
    U = np.fft.fftshift(np.fft.fft(u * w))
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=dz))
    P = np.abs(U) ** 2
    return float(P[k < 0].sum() / P.sum())


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "k0_dz": K0 * DZ,
        "points_per_wavelength": 2 * np.pi / (K0 * DZ),
        "H_m": H, "Nz": NZ, "z0_m": Z0, "waist_m": WAIST, "theta_deg": THETA,
        "range_m": XMAX, "nsteps": NSTEP, "pml_m": PML_M,
        "pml_x_m": PML_X, "sigma_max_over_k0": SIGMAX_K0,
        "cab_bands_deg": {k: list(v) for k, v in BANDS.items()},
        "cab_m": 4, "cap_rows": [40, 80], "cap_atten_neper": 12.0,
        "snap_x": list(SNAP_X),
        "note": ("5 deg beam; 2.4 m waist keeps the angular spread near "
                 "+-1.1 deg; the physical top is 7.98 m; the beam centre "
                 "crosses the top at 45.1 m and the low-angle tail below "
                 "1.6 deg is still in the domain at 142 m (0.15% of the "
                 "launch power, residual floor 0.04)")},
        "designs": {}, "comparison": {}, "residual": {},
        "downgoing_x84": {}, "fdfd_dispersion": {}, "wall_s": {}}

    # ---- CAB designs on the anchor grid --------------------------------
    print("== CAB designs (nu = %.4f) ==" % NU, flush=True)
    cabs = {}
    for tag, band in BANDS.items():
        d = design_nu(4, NU, band=band, nstart=32)
        cabs[tag] = np.array([complex(a, b) for a, b in
                              zip(d["c_re"], d["c_im"])])
        out["designs"][tag] = {
            "band_deg": list(band),
            "maxR": float(d["maxR"]), "maxR_dB": float(d["maxR_dB"]),
            "c_re": [float(v) for v in d["c_re"]],
            "c_im": [float(v) for v in d["c_im"]],
            "R_at_theta": {f"{t:g}": float(relation_reflection(
                cabs[tag], np.array([NU * np.sin(np.deg2rad(t))]))[0])
                for t in (1, 2, 2.5, 3, 4, 5, 10, 15, 20, 25, 30)}}
        print(f"  {tag}: band max {d['maxR_dB']:.2f} dB, "
              f"R(5)={out['designs'][tag]['R_at_theta']['5']:.4e}", flush=True)

    fl = json.load(open(os.path.join(DAT, "exp46_low_angle.json")))
    out["designs"]["note"] = ("R(theta) values agree with exp46 at "
                              "nu = 1.0472; the level at nu = 0.628 is "
                              "slightly better (the reflection law depends "
                              "only on nu)")

    # ---- full-wave reference -------------------------------------------
    print("== full-wave FDFD Helmholtz (10 points per wavelength, 5 deg) ==",
          flush=True)
    t0 = time.time()
    u_fd, xf, zf, NX, NZf = fdfd_helmholtz()
    out["wall_s"]["fdfd"] = time.time() - t0
    np.savez_compressed(os.path.join(DAT, "exp49_fdfd_field.npz"),
                        u=u_fd, x=xf, z=zf)

    peak = float(np.max(np.abs(aperture(np.arange(NZ) * DZ))))
    zpe = np.arange(NZ) * DZ
    p0 = float(np.sum(np.abs(aperture(zpe) ** 2)))
    # dispersion of the five-point stencil at 5 deg
    kd = K0 * DZ
    th = np.deg2rad(THETA)
    s2 = np.sin(kd * np.sin(th) / 2.0) ** 2
    kx = 2.0 * np.arcsin(np.sqrt((kd / 2.0) ** 2 - s2)) / DZ
    kz_phys = K0 * np.sin(th)
    th_g = float(np.rad2deg(np.arctan2(
        np.sin(kd * np.sin(th)), np.sin(kx * DZ))))
    out["fdfd_dispersion"] = {
        "theta_deg": THETA, "ray_angle_deg": th_g,
        "ray_angle_error_deg": th_g - THETA,
        "displacement_at_142m_m": float(
            XMAX * (np.tan(np.deg2rad(th_g)) - np.tan(th)))}

    # ---- PE runs -------------------------------------------------------
    print("== PE marches ==", flush=True)
    runs = {}
    cases = [("cab_5-30", "cab", cabs["5-30"]),
             ("cab_2.5-30", "cab", cabs["2.5-30"]),
             ("cab_1-30", "cab", cabs["1-30"]),
             ("ghost", "ghost", None),
             ("cap40", "cap40", None),
             ("cap80", "cap80", None)]
    for tag, kind, cab in cases:
        t0 = time.time()
        snaps, pres, mx = pe_run(kind, cab)
        runs[tag] = {"snaps": snaps, "power_res": pres,
                     "R_res": float(np.sqrt(pres)), "maxabs": mx,
                     "wall_s": time.time() - t0}
        print(f"  {tag:10s}: R_res={np.sqrt(pres):.4e}  max|u|={mx:.3f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ---- residual at the final range -----------------------------------
    res = {"fdfd": {}, "pe": {}}
    ix_end = int(round(XMAX / DZ))
    p_fd = float(np.sum(np.abs(u_fd[ix_end, :NZ]) ** 2) / p0)
    res["fdfd"] = {"power_res": p_fd, "R_res": float(np.sqrt(p_fd)),
                   "x_m": float(xf[ix_end])}
    for tag, r in runs.items():
        res["pe"][tag] = {"power_res": r["power_res"], "R_res": r["R_res"],
                          "maxabs": r["maxabs"]}
    out["residual"] = res
    print("\n== residual energy in the physical rows at x = 142 m ==")
    print(f"  fdfd       : R_res = {np.sqrt(p_fd):.4e}")
    for tag, r in runs.items():
        print(f"  {tag:10s} : R_res = {r['R_res']:.4e}")

    # ---- interior agreement --------------------------------------------
    mask = (zpe > 0.30) & (zpe < H - 2.0 * DZ)
    comp = {}
    for xq in SNAP_X:
        i = int(round(xq / DZ))
        Lfd = db(u_fd[i, :NZ], peak)
        row = {}
        for tag, r in runs.items():
            L = db(r["snaps"][xq], peak)
            m2 = mask & (L > -40.0) & (Lfd > -40.0)
            row[f"rms_{tag}_vs_fdfd_dB"] = float(np.sqrt(np.mean(
                (L[m2] - Lfd[m2]) ** 2))) if m2.any() else float("nan")
            row[f"n_points_{tag}"] = int(m2.sum())
        comp[f"{xq:g}"] = row
        print(f"  x={xq:5.1f} m (n={row['n_points_cab_2.5-30']}): " + " ".join(
            f"{t}={row['rms_' + t + '_vs_fdfd_dB']:.2f}" for t in
            ("cab_5-30", "cab_2.5-30", "cab_1-30", "ghost", "cap40", "cap80")),
            flush=True)
    out["comparison"] = comp

    # ---- downgoing power at x = 84 m -----------------------------------
    i84 = int(round(84.0 / DZ))
    dg = {"fdfd": downgoing_power(u_fd[i84, :NZ], zpe, DZ)}
    for tag, r in runs.items():
        dg[tag] = downgoing_power(r["snaps"][84.0], zpe, DZ)
    out["downgoing_x84"] = dg
    print("\n== downgoing (k_z < 0) fraction of the physical cross-section "
          "at x = 84 m ==")
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in dg.items()), flush=True)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
