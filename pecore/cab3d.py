# -*- coding: utf-8 -*-
"""Compact absorbing boundary (CAB) in the three-dimensional ADI marcher.

The two-dimensional CAB (:mod:`pecore.cab`) replaces the ghost row of the
vertical sweep by the m-th order one-sided relation

    psi_{N+1} + c_1 psi_N + ... + c_m psi_{N+1-m} = 0 .

In three dimensions the transverse plane is advanced by the Peaceman-Rachford
splitting ``(1 + c_L L_y)(1 + c_L L_z)``; the boundary relation acts on the
vertical factor only, so the y sweep is untouched and the z sweep is the same
m-band system that :class:`pecore.cab.PE2DCAB` solves, applied independently to
every cross-range line.  No extra unknown is introduced; the last row of the
z matrix has lower bandwidth ``m`` and the sweep uses a banded LU,
``solve_banded((m, 1), ...)``.

The lower boundary is PEC (``psi = 0``).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .marcher import gaussian_field
from .pade import PADE22, refractivity_half
from .atmosphere import profile_n2
from .terrain import cutcell_weights, surface_cells


class PE3DCAB:
    """Three-dimensional (x,y,z) ADI marcher with an m-row CAB on top."""

    def __init__(self, k0, dy, Ny, dz, Nz, dx, c, n2=None, pade=PADE22,
                 n2x=None, terrain="staircase"):
        self.k0 = float(k0)
        self.dy = float(dy); self.Ny = int(Ny)
        self.dz = float(dz); self.Nz = int(Nz)
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Dy = 1.0 / (self.k0 ** 2 * self.dy ** 2)
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)

        self.c = np.asarray(c, dtype=complex).ravel()
        self.m = self.c.size
        #: ``"staircase"`` (nearest grid row) or ``"cutcell"`` sub-cell terrain.
        self.terrain = str(terrain)
        if self.terrain not in ("staircase", "cutcell"):
            raise ValueError("terrain must be 'staircase' or 'cutcell'")

        if n2 is None:
            n2 = np.ones(self.Nz)
        n2 = np.asarray(n2, dtype=float)
        #: 1-D (z,) or 2-D (Ny, Nz); the latter allows a y-varying medium.
        if n2.ndim == 1:
            n2 = n2 if n2.shape == (self.Nz,) else np.resize(n2, self.Nz)
        elif n2.shape != (self.Ny, self.Nz):
            n2 = np.resize(n2, (self.Ny, self.Nz))
        self.n2 = n2
        self.refr = refractivity_half(self.k0, self.dx, self.n2)
        self.n2x = n2x
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]

        self._zy = [self._template_y(cL) for cL in self.cL]
        self._zz = [self._build_z(cL) for cL in self.cL]

    # ------------------------------------------------------------------ #
    def _refr_at(self, x):
        """Strang half step for the range-dependent profile at range ``x``."""
        n2 = profile_n2(self.n2x, x, self.Nz)
        return refractivity_half(self.k0, self.dx, n2)

    def reset(self):
        """Restart the range counter (needed for a new march with ``n2x``)."""
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

    # ------------------------------------------------------------------ #
    def _template_y(self, cL):
        Ny = self.Ny
        off = cL * self.Dy
        ab = np.zeros((3, Ny), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        return ab

    def _rhs_y(self, u, cR):
        off = cR * self.Dy
        rhs = np.empty_like(u)
        rhs[1:-1, :] = u[1:-1, :] + off * (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :])
        rhs[0, :] = u[0, :] + off * (u[1, :] - 2.0 * u[0, :])
        rhs[-1, :] = u[-1, :] + off * (u[-2, :] - 2.0 * u[-1, :])
        return rhs

    def _build_z(self, cL):
        """m-band z matrix: interior rows plus the eliminated top row."""
        Nz, m = self.Nz, self.m
        off = cL * self.Dz
        ab = np.zeros((m + 2, Nz), dtype=complex)
        row = lambda i, j: 1 + i - j
        for i in range(1, Nz - 1):
            ab[row(i, i), i] = 1.0 - 2.0 * off
            ab[row(i, i - 1), i - 1] = off
            ab[row(i, i + 1), i + 1] = off
        ab[row(0, 0), 0] = 1.0                      # lower PEC row
        iN = Nz - 1
        ab[row(iN, iN), iN] = 1.0 + (-self.c[0] - 2.0) * off
        ab[row(iN, iN - 1), iN - 1] = (1.0 - self.c[1]) * off
        for j in range(3, m + 1):
            ab[row(iN, iN - (j - 1)), iN - (j - 1)] = -self.c[j - 1] * off
        return ab

    def _rhs_z(self, u, cR):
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

    # ------------------------------------------------------------------ #
    # terrain: the surface is an interior row, so the last (CAB) row and its
    # lower bandwidth are untouched.
    # ------------------------------------------------------------------ #
    def _patch_terrain(self, ab, cL, iz_h):
        """Replace interior row ``iz_h`` by the PEC (Dirichlet) terrain row."""
        ab[0, iz_h + 1] = 0.0            # A[iz_h, iz_h+1]
        ab[2, iz_h - 1] = 0.0            # A[iz_h, iz_h-1]
        ab[1, iz_h] = 1.0                # A[iz_h, iz_h]
        ab[0, iz_h] = 0.0                # A[iz_h-1, iz_h]

    def _rhs_z_terrain(self, u, cR, iz_h):
        """``_rhs_z`` with row ``iz_h`` closed by the terrain condition."""
        rhs = self._rhs_z(u, cR)
        if 0 < iz_h < self.Nz - 1:
            rhs[iz_h] = 0.0
        return rhs

    def _patch_cutcell(self, ab, cL, i, theta):
        """Row ``i`` Dirichlet plus the sub-cell row ``i+1`` (banded m-band)."""
        off = cL * self.Dz
        diag, up = cutcell_weights(theta)
        if i > 0:
            ab[2, i - 1] = 0.0           # A[i, i-1]
            ab[0, i] = 0.0               # A[i-1, i]
        ab[1, i] = 1.0                   # A[i, i]
        ab[0, i + 1] = 0.0               # A[i, i+1]
        ab[2, i] = 0.0                   # A[i+1, i]
        ab[1, i + 1] = 1.0 + off * diag
        ab[0, i + 2] = off * up          # A[i+1, i+2]

    def _rhs_z_cutcell(self, u, cR, i, theta):
        """Explicit side of the cut-cell row ``i+1``."""
        diag, up = cutcell_weights(theta)
        return (u[i + 1] + cR * self.Dz * (diag * u[i + 1] + up * u[i + 2]))

    def _terrain_row(self, terrain_h):
        if terrain_h is None:
            return None
        h = np.atleast_1d(np.asarray(terrain_h, dtype=float)).ravel()
        if h.size == 1:
            h = np.full(self.Ny, h[0])
        elif h.size != self.Ny:
            raise ValueError(f"terrain_h has {h.size} values, expected 1 or {self.Ny}")
        return h

    def _terrain_iz(self, h_arr):
        iz = np.rint(h_arr / self.dz).astype(int)
        return np.clip(iz, 0, self.Nz - 2)

    def _apply_terrain(self, u, h_arr, iz_arr):
        """Mask the field below the terrain surface (terrain-masking method)."""
        if h_arr is None:
            return u
        for iy in range(self.Ny):
            iz_h = int(iz_arr[iy])
            if iz_h > 0:
                u[iy, :iz_h] = 0.0
        return u

    # ------------------------------------------------------------------ #
    def initial_field(self, z_ant, waist_y, waist_z, theta_deg=0.0, y0=0.0):
        y = (np.arange(self.Ny) - self.Ny // 2) * self.dy
        z = np.arange(self.Nz) * self.dz
        Y, Z = np.meshgrid(y, z, indexing="ij")
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = gaussian_field(Y, Z, 0.0, kz, waist_y, waist_z, y0=y0, z0=z_ant)
        return self.apply_lower(u)

    def apply_lower(self, u):
        u[:, 0] = 0.0
        return u

    def step(self, u, terrain_h=None):
        """Advance one range step, optionally over a terrain height field.

``terrain_h`` is ``None`` (flat, bit-identical to the flat path), a
        scalar, or one height per cross-range line.  The terrain row is an
        interior row of the banded z sweep; the CAB row stays the last row.
        """
        if self.n2x is not None:
            self.refr = self._refr_at((self._step_i + 0.5) * self.dx)
            self._step_i += 1
        u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
        h_arr = self._terrain_row(terrain_h)
        iz_arr = None
        cells = None
        if h_arr is not None and self.terrain == "cutcell":
            cells = surface_cells(h_arr, self.dz, self.Nz - 3)
        elif h_arr is not None:
            iz_arr = self._terrain_iz(h_arr)
        for j in range(len(self.cL)):
            u = solve_banded((1, 1), self._zy[j], self._rhs_y(u, self.cR[j]))
            out = np.empty_like(u)
            if h_arr is None:
                for iy in range(self.Ny):
                    out[iy, :] = solve_banded((self.m, 1), self._zz[j],
                                              self._rhs_z(u[iy, :], self.cR[j]))
            else:
                for iy in range(self.Ny):
                    ab = self._zz[j].copy()
                    if cells is not None:
                        i_h, th = int(cells[0][iy]), float(cells[1][iy])
                    else:
                        i_h, th = int(iz_arr[iy]), 0.0
                    if th == 0.0:
                        iz_h = i_h
                        if 0 < iz_h < self.Nz - 1:
                            self._patch_terrain(ab, self.cL[j], iz_h)
                        out[iy, :] = solve_banded(
                            (self.m, 1), ab,
                            self._rhs_z_terrain(u[iy, :], self.cR[j], iz_h))
                    else:
                        self._patch_cutcell(ab, self.cL[j], i_h, th)
                        rhs = self._rhs_z(u[iy, :], self.cR[j])
                        rhs[i_h] = 0.0
                        rhs[i_h + 1] = self._rhs_z_cutcell(
                            u[iy, :], self.cR[j], i_h, th)
                        out[iy, :] = solve_banded((self.m, 1), ab, rhs)
            u = out
        u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
        if cells is not None:
            i_arr, th_arr = cells
            for iy in range(self.Ny):
                stop = int(i_arr[iy]) + (0 if th_arr[iy] == 0.0 else 1)
                u[iy, :stop] = 0.0
        else:
            u = self._apply_terrain(u, h_arr, iz_arr)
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
