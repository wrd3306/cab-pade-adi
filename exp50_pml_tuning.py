# -*- coding: utf-8 -*-
"""Tune the top PML for a 5 deg beam: measure the downgoing fraction at x=84
on a 6-points-per-wavelength test grid."""
import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.05
NZ = 161            # 8.0 m
H = (NZ - 1) * DZ
Z0 = 4.0
WAIST = 2.4
THETA = 5.0
XMAX = 100.0
PML_X = 2.0
NSTEP = int(round(XMAX / DX))


def aperture(z):
    kz = K0 * np.sin(np.deg2rad(THETA))
    return np.exp(-((z - Z0) / WAIST) ** 2) * np.exp(1j * kz * z)


def solve(pml_m, sigmax, xmax=100.0):
    NX = int(round((xmax + PML_X) / DZ)) + 1
    NZf = int(round((H + pml_m) / DZ)) + 1
    x = np.arange(NX) * DZ
    z = np.arange(NZf) * DZ
    sx = np.ones(NX, dtype=complex)
    m = x > xmax
    sx[m] = 1.0 + 1j * sigmax * K0 * ((x[m] - xmax) / PML_X) ** 2 / K0
    sz = np.ones(NZf, dtype=complex)
    m = z > H
    sz[m] = 1.0 + 1j * sigmax * K0 * ((z[m] - H) / pml_m) ** 2 / K0
    bx = 1.0 / (0.5 * (sx[:-1] + sx[1:])) ** 2
    bz = 1.0 / (0.5 * (sz[:-1] + sz[1:])) ** 2
    N = NX * NZf
    idx = lambda i, j: i * NZf + j
    ap = aperture(z).astype(complex)
    ap[0] = 0.0
    rows, cols, vals = [], [], []
    dirich = {}
    for j in range(NZf):
        dirich[idx(0, j)] = ap[j]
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
    t0 = time.time()
    u = spla.spsolve(A, b, permc_spec="COLAMD").reshape(NX, NZf)
    return u, x, z, time.time() - t0


def downgoing(u, n):
    w = np.hanning(n)
    U = np.fft.fftshift(np.fft.fft(u * w))
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=DZ))
    P = np.abs(U) ** 2
    return float(P[k < 0].sum() / P.sum())


def main():
    for pml_m, sigmax in ((3.0, 3.0), (6.0, 0.5), (6.0, 1.0), (8.0, 0.6),
                          (8.0, 1.0), (10.0, 0.5), (10.0, 0.8)):
        u, x, z, wall = solve(pml_m, sigmax)
        i84 = int(round(84.0 / DZ))
        iend = int(round(100.0 / DZ))
        p0 = float(np.sum(np.abs(aperture(np.arange(NZ) * DZ)) ** 2))
        rres = float(np.sqrt(np.sum(np.abs(u[iend, :NZ]) ** 2) / p0))
        dg = downgoing(u[i84, :NZ], NZ)
        print(f"L={pml_m:4.1f} sigma={sigmax:4.1f}: R_res={rres:.4f} "
              f"downgoing(84m)={dg:.4f}  ({wall:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
