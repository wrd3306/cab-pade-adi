# -*- coding: utf-8 -*-
"""Stretched-coordinate absorbing cap for the FD-PE upper boundary.

Motivation
---------------
The single-row ghost condition ``d_z psi = i alpha psi`` is *reactive* when
``alpha`` is real: it reshuffles the modal content of the field but removes no
energy from the domain (the discrete system is closed).  In the duct experiment
the total power is unchanged to 1e-4 over 50 km, while an anechoic reference
loses a small, finite fraction.  Absorption requires either a complex
``alpha`` (which reflects) or a gradual lossy region.

This module adds ``ncap`` stretched rows above the physical domain,

    z -> z' with  d/dz -> (1/s) d/dz,   s(z) = 1 + i sigma(z)/k0,
    sigma(z) = sigma_max ((z - Zmax)/L)^2 ,

and terminates the cap with a Dirichlet row.  The stretch is smooth (quadratic)
so that the reflection from the cap entrance is small, and the attenuation is
set by ``atten_neper`` (total one-way attenuation in nepers over the cap).

Cost: ``ncap`` extra vertical unknowns.  A conventional PML needs an order of
magnitude more rows for the same reflection level; that trade-off is what
``exp6_cost`` measures.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .pade import NARROW, PADE22, refractivity_half


class PE2DStretched:
    """2-D (x,z) marcher with a stretched absorbing cap on top."""

    def __init__(self, k0, dz, Nz, dx, ncap=0, n2=None, pade=PADE22,
                 Zs=0.0, atten_neper=12.0, both_full_refr=False):
        self.k0 = float(k0)
        self.dz = float(dz)
        self.Nz_phys = int(Nz)
        self.ncap = int(ncap)
        self.Nz = self.Nz_phys + self.ncap
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Zs = complex(Zs)
        self.both_full_refr = bool(both_full_refr)
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)

        n2 = np.ones(self.Nz_phys) if n2 is None else np.asarray(n2, dtype=float)
        n2 = n2 if n2.shape == (self.Nz_phys,) else np.resize(n2, self.Nz_phys)
        n2f = np.concatenate([n2, np.full(self.ncap, n2[-1])])
        self.n2 = n2f
        self.refr = refractivity_half(self.k0, self.dx, n2f, both_full=self.both_full_refr)

        # ---- stretch profile -------------------------------------------
        z = np.arange(self.Nz) * self.dz
        self.sigma = np.zeros(self.Nz)
        if self.ncap > 0:
            L = self.ncap * self.dz
            z0 = (self.Nz_phys - 1) * self.dz
            m = z > z0
            sig_max = 3.0 * atten_neper / L
            self.sigma[m] = sig_max * ((z[m] - z0) / L) ** 2
        self.s = 1.0 + 1j * self.sigma / self.k0
        s_half = np.empty(self.Nz, dtype=complex)
        s_half[:-1] = 0.5 * (self.s[:-1] + self.s[1:])
        s_half[-1] = self.s[-1]
        self.s_half = s_half

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self._ab = [self._build(cL) for cL in self.cL]

    # ------------------------------------------------------------------ #
    def _build(self, cL):
        Nz = self.Nz
        sup = 1.0 / (self.s[:-1] * self.s_half[:-1] * self.dz ** 2)
        sub = 1.0 / (self.s[1:] * self.s_half[:-1] * self.dz ** 2)
        off_sup = cL * sup / self.k0 ** 2
        off_sub = cL * sub / self.k0 ** 2
        ab = np.zeros((3, Nz), dtype=complex)
        ab[0, 1:] = off_sup
        ab[2, :-1] = off_sub
        ab[1, 1:-1] = 1.0 - off_sup[:-1] - off_sub[1:]
        # lower boundary
        if abs(self.Zs) < 1e-15:
            ab[0, 1] = 0.0
            ab[1, 0] = 1.0
        else:
            ab[0, 1] = 2.0 * cL * self.Dz
            ab[1, 0] = 1.0 - 2.0 * cL * self.Dz + 2j * cL * self.Dz * self.dz * self.k0 * self.Zs
        # upper termination (Dirichlet at the top of the cap, or ghost row if no cap)
        if self.ncap > 0:
            ab[0, -1] = 0.0
            ab[2, -2] = 0.0
            ab[1, -1] = 1.0
        return ab

    def initial_field(self, z, z_ant, waist, theta_deg=0.0):
        from .marcher import gaussian_field
        u = gaussian_field(np.zeros_like(z), z, 0.0,
                           self.k0 * np.sin(np.deg2rad(theta_deg)), 1.0, waist,
                           z0=z_ant).astype(complex)
        if self.ncap > 0:
            u = np.concatenate([u, np.zeros(self.ncap, dtype=complex)])
        return self.apply_lower(u)

    def apply_lower(self, u):
        if abs(self.Zs) < 1e-15:
            u[0] = 0.0
        else:
            u[0] = u[1] / (1.0 - 1j * self.dz * self.k0 * self.Zs)
        return u

    def _rhs(self, u, cR):
        Nz = self.Nz
        sup = 1.0 / (self.s[:-1] * self.s_half[:-1] * self.dz ** 2)
        sub = 1.0 / (self.s[1:] * self.s_half[:-1] * self.dz ** 2)
        rhs = np.empty(Nz, dtype=complex)
        rhs[1:-1] = (u[1:-1]
                     + cR * sup[:-1] / self.k0 ** 2 * (u[2:] - u[1:-1])
                     + cR * sub[1:] / self.k0 ** 2 * (u[:-2] - u[1:-1]))
        if abs(self.Zs) < 1e-15:
            rhs[0] = 0.0
        else:
            off = cR * self.Dz
            rhs[0] = u[0] + off * (2.0 * u[1]
                                   + (-2.0 + 2j * self.dz * self.k0 * self.Zs) * u[0])
        if self.ncap > 0:
            rhs[-1] = 0.0
        return rhs

    def step(self, u):
        u = u * self.refr
        for j in range(len(self.cL)):
            u = solve_banded((1, 1), self._ab[j], self._rhs(u, self.cR[j]))
        u = u * self.refr
        return u

    def run(self, u0, nsteps, save_every=1, store=False):
        u = u0.copy()
        for _ in range(nsteps):
            u = self.step(u)
        return u[:self.Nz_phys]
