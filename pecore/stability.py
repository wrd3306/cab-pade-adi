# -*- coding: utf-8 -*-
"""Global (non-normal) diagnostics for the upper-boundary row.

The boundary theories of the paper are per-mode statements.  A finite column
is a non-normal operator: the eigenvalues of one range step may all lie in the
unit disc and the march still amplify a boundary-localised initial field for
many steps.  This module builds the *dense* one-step vertical operator

    T = A_2^{-1} B_2 A_1^{-1} B_1

for the two-pole Collins split-step Pade(2,2) scheme (homogeneous medium,
PEC lower row, upper row either a CAB relation or the first-order ghost row),
so that the quantities used in the stability section can be computed directly:

* ``singular_values`` and the leading right singular vector (worst-case
  one-step gain);
* the numerical abscissa ``max Re <v,Tv>/<v,v>`` (the symmetric part of T);
* the spectrum and the boundary weight of eigenvectors.

It is deliberately independent of the marcher: the matrix is assembled from
the same rows as :mod:`pecore.cab` and :mod:`pecore.marcher` and checked
against them in the experiments.
"""

from __future__ import annotations

import numpy as np

PADE22 = ((0.361803, 0.095492), (0.138197, 0.654508))


def cab_dense_matrices(N, dz, k0, dx, c, m=None, pade=PADE22):
    """Dense ``(A_j, B_j)`` for the two Pade poles, CAB upper row.

    ``A_j`` is the implicit matrix and ``B_j`` the explicit one; the last row
    is the eliminated boundary row of :func:`pecore.cab.PE2DCAB._build`.
    """
    c = np.asarray(c, dtype=complex).ravel()
    m = c.size if m is None else int(m)
    Dz = 1.0 / (k0 * k0 * dz * dz)
    h = k0 * dx
    out = []
    for a, b in pade:
        cL = b - 0.5j * h * a
        cR = b + 0.5j * h * a
        mats = []
        for cj in (cL, cR):
            off = cj * Dz
            M = np.zeros((N, N), dtype=complex)
            idx = np.arange(1, N - 1)
            M[idx, idx] = 1.0 - 2.0 * off
            M[idx, idx - 1] = off
            M[idx, idx + 1] = off
            M[0, 0] = 1.0
            iN = N - 1
            M[iN, iN] = 1.0 + (-c[0] - 2.0) * off
            M[iN, iN - 1] = (1.0 - c[1]) * off
            for j in range(3, m + 1):
                M[iN, iN - (j - 1)] = -c[j - 1] * off
            mats.append(M)
        out.append(tuple(mats))
    return out


def ghost_dense_matrices(N, dz, k0, dx, alpha, pade=PADE22):
    """Dense ``(A_j, B_j)`` for the first-order ghost row with the canonical assembly."""
    Dz = 1.0 / (k0 * k0 * dz * dz)
    h = k0 * dx
    out = []
    for a, b in pade:
        cL = b - 0.5j * h * a
        cR = b + 0.5j * h * a
        mats = []
        for cj in (cL, cR):
            off = cj * Dz
            M = np.zeros((N, N), dtype=complex)
            idx = np.arange(1, N - 1)
            M[idx, idx] = 1.0 - 2.0 * off
            M[idx, idx - 1] = off
            M[idx, idx + 1] = off
            M[0, 0] = 1.0
            iN = N - 1
            M[iN, iN] = 1.0 - 2.0 * off + 2j * off * dz * alpha
            M[iN, iN - 1] = 2.0 * off
            mats.append(M)
        out.append(tuple(mats))
    return out


def step_matrix(pairs):
    """Assemble ``T = A_2^{-1} B_2 A_1^{-1} B_1`` from dense matrix pairs."""
    N = pairs[0][0].shape[0]
    T = np.eye(N, dtype=complex)
    for A, B in pairs:
        T = np.linalg.solve(A, B @ T)
    return T


def cab_step_matrix(N, dz, k0, dx, c, m=None, pade=PADE22):
    return step_matrix(cab_dense_matrices(N, dz, k0, dx, c, m, pade))


def ghost_step_matrix(N, dz, k0, dx, alpha, pade=PADE22):
    return step_matrix(ghost_dense_matrices(N, dz, k0, dx, alpha, pade))


def svd_summary(T, nkeep=1):
    """Singular values and the leading right singular vector(s)."""
    U, s, Vh = np.linalg.svd(T, full_matrices=False)
    return {
        "sigma_max": float(s[0]),
        "sigma_2": float(s[1]) if s.size > 1 else None,
        "singular_values_head": [float(v) for v in s[:8]],
        "right_singular_vectors": [Vh[k].conj().copy() for k in range(nkeep)],
    }


def abscissa(T):
    """Numerical abscissa ``lambda_max((T + T^H)/2)``."""
    sym = 0.5 * (T + T.conj().T)
    return float(np.linalg.eigvalsh(sym)[-1])


def spectrum_stats(T, top_k=10):
    """Spectral radius, eigenvalue counts above one, and boundary-localised
    eigenpairs (eigenvector weight on the last row)."""
    ev, V = np.linalg.eig(T)
    mag = np.abs(ev)
    bw = np.abs(V[-1, :]) / np.linalg.norm(V, axis=0)
    order = np.argsort(mag)[::-1][:top_k]
    bsel = np.argsort(bw)[::-1][:top_k]
    return {
        "spectral_radius": float(mag.max()),
        "n_above_1p1e9": int(np.sum(mag > 1.0 + 1e-9)),
        "n_above_1p1e12": int(np.sum(mag > 1.0 + 1e-12)),
        "top_eigenvalues": [
            {"re": float(ev[i].real), "im": float(ev[i].imag),
             "abs": float(mag[i]), "boundary_weight": float(bw[i])}
            for i in order],
        "top_boundary_eigenvalues": [
            {"re": float(ev[i].real), "im": float(ev[i].imag),
             "abs": float(mag[i]), "boundary_weight": float(bw[i])}
            for i in bsel],
    }
