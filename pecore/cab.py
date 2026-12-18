# -*- coding: utf-8 -*-
"""Compact absorbing boundary (CAB) for the FD-PE upper boundary.

The boundary condition is the m-th order one-sided relation

    psi_{N+1} + c_1 psi_N + ... + c_m psi_{N+1-m} = 0 ,          (1)

i.e. the ghost value is extrapolated from m interior values.  Substituting
(1) into the last row of the z sweep turns that row into an m-band row:

    [1 - (2 + c_1) gamma] psi_N + (1 - c_2) gamma psi_{N-1}
        - sum_{j=3}^{m} c_j gamma psi_{N+1-j} = RHS_N ,
    gamma = c_L / (k0^2 dz^2) ,

and the same elimination is applied to the explicit side.  Interior rows are
unchanged, so the z sweep stays banded with lower bandwidth m.

Design / reflection
-------------------
For a mode ``lambda = exp(i k_z dz)`` the relation (1) is satisfied when
``P(lambda) = lambda^m + c_1 lambda^{m-1} + ... + c_m = 0``.  The reflection
of the relation for a unit-circle mode is

    R_rel(lambda) = |P(lambda) / P(lambda^-1)|
                  = prod_j |lambda - r_j| / |1 - r_j lambda| ,     (2)

with ``r_j`` the roots of ``P`` (complex Higdon product form).  If all roots
lie in the unit disc the relation is dissipative (its own modes decay towards
the boundary).  ``R_rel(0) = 1`` is structural: at normal incidence a
one-sided relation cannot distinguish incident from reflected.

``PE2DCAB`` implements (1) in the Collins split-step Pade(2,2) march of
:mod:`pecore.marcher`.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .pade import PADE22, refractivity_half
from .atmosphere import profile_n2


# --------------------------------------------------------------------------
def relation_reflection(c, kd):
    r"""Reflection (2) as ``|P/Q|``, ``z = exp(i kd)``.  ``kd`` may be array."""
    c = np.asarray(c, dtype=complex)
    m = c.size
    z = np.exp(1j * np.asarray(kd, dtype=complex))
    P = z + c[0] + sum(c[j] / z ** j for j in range(1, m))
    Q = 1.0 / z + c[0] + sum(c[j] * z ** j for j in range(1, m))
    return np.abs(P / Q)


def relation_reflection_roots(c, kd):
    r"""Reflection (2) in the product form, used as a cross-check."""
    c = np.asarray(c, dtype=complex)
    r = np.roots(np.r_[1.0, c])
    z = np.exp(1j * np.asarray(kd, dtype=complex))
    out = np.ones_like(z, dtype=float)
    for rj in r:
        out = out * np.abs(z - rj) / np.abs(1.0 - rj * z)
    return out


def coeffs_from_roots(rho, phi):
    r"""Monic polynomial coefficients ``[c_1, ..., c_m]`` from roots."""
    return np.poly(np.asarray(rho) * np.exp(1j * np.asarray(phi)))[1:]


# --------------------------------------------------------------------------
class PE2DCAB:
    """2-D (x,z) marcher whose upper row is the m-th order CAB relation."""

    def __init__(self, k0, dz, Nz, dx, c, n2=None, pade=PADE22, Zs=0.0,
                 both_full_refr=False, omit_leading_one=False, n2x=None):
        self.k0 = float(k0)
        self.dz = float(dz)
        self.Nz = int(Nz)
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)
        self.Zs = complex(Zs)
        self.both_full_refr = bool(both_full_refr)
        self.omit_leading_one = bool(omit_leading_one)
        self.c = np.asarray(c, dtype=complex).ravel()
        self.m = self.c.size

        n2 = np.ones(self.Nz) if n2 is None else np.asarray(n2, dtype=float)
        self.n2 = n2 if n2.shape == (self.Nz,) else np.resize(n2, self.Nz)
        self.refr = refractivity_half(self.k0, self.dx, self.n2,
                                      both_full=self.both_full_refr)
        self.n2x = n2x
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]

    # ------------------------------------------------------------------ #
    def _refr_at(self, x):
        n2 = profile_n2(self.n2x, x, self.Nz)
        return refractivity_half(self.k0, self.dx, n2,
                                 both_full=self.both_full_refr)

    def reset(self):
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

    # ------------------------------------------------------------------ #
    def _build(self, cL):
        """Last row of the m-band z matrix (see module docstring)."""
        Nz, m = self.Nz, self.m
        off = cL * self.Dz
        ab = np.zeros((m + 2, Nz), dtype=complex)
        row = lambda i, j: 1 + i - j          # solve_banded: (l,u)=(m,1)
        for i in range(1, Nz - 1):
            ab[row(i, i), i] = 1.0 - 2.0 * off
            ab[row(i, i - 1), i - 1] = off
            ab[row(i, i + 1), i + 1] = off
        ab[row(0, 0), 0] = 1.0                # lower PEC row
        iN = Nz - 1
        # interior operator at row N with psi_{N+1} eliminated using (1)
        diag_one = 0.0 if self.omit_leading_one else 1.0
        ab[row(iN, iN), iN] = diag_one + (-self.c[0] - 2.0) * off
        ab[row(iN, iN - 1), iN - 1] = (1.0 - self.c[1]) * off
        for j in range(3, m + 1):
            ab[row(iN, iN - (j - 1)), iN - (j - 1)] = -self.c[j - 1] * off
        return ab

    def _rhs(self, u, cR):
        Nz, m = self.Nz, self.m
        off = cR * self.Dz
        rhs = np.empty(Nz, dtype=complex)
        rhs[1:-1] = u[1:-1] + off * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        rhs[0] = 0.0
        iN = Nz - 1
        s = -self.c[0] * u[iN]
        for j in range(2, m + 1):
            s -= self.c[j - 1] * u[iN - (j - 1)]
        rhs[iN] = u[iN] + off * (s - 2.0 * u[iN] + u[iN - 1])
        return rhs

    def step(self, u):
        if self.n2x is not None:
            self.refr = self._refr_at((self._step_i + 0.5) * self.dx)
            self._step_i += 1
        u = u * self.refr
        for j in range(len(self.cL)):
            u = solve_banded((self.m, 1), self._build(self.cL[j]),
                             self._rhs(u, self.cR[j]))
        u = u * self.refr
        return u

    # ------------------------------------------------------------------ #
    def initial_field(self, z, z_ant, waist, theta_deg=0.0):
        from .marcher import gaussian_field
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = gaussian_field(np.zeros_like(z), z, 0.0, kz, 1.0, waist,
                           z0=z_ant).astype(complex)
        return self.apply_lower(u)

    def apply_lower(self, u):
        if abs(self.Zs) < 1e-15:
            u[0] = 0.0
        else:
            u[0] = u[1] / (1.0 - 1j * self.dz * self.k0 * self.Zs)
        return u

    def run(self, u0, nsteps, store=False, save_every=1):
        if self.n2x is not None:
            self.reset()
        u = u0.copy()
        hist = []
        for n in range(nsteps):
            u = self.step(u)
            if store and (n + 1) % save_every == 0:
                hist.append(u.copy())
        return u, hist
