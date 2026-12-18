# -*- coding: utf-8 -*-
"""Three-dimensional ADI marcher with a stretched absorbing cap.

The y sweep is unchanged (tridiagonal in ``y`` for every ``z`` line); the z
sweep carries the complex stretch of :mod:`pecore.cap`, so its banded matrix is
constant across ``y`` and is factorised once per pole.  The only per-line work
is the right-hand side.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .pade import PADE22, refractivity_half
from .terrain import cutcell_weights, surface_cells


class PE3DStretched:
    """3-D (x,y,z) ADI marcher with ``ncap`` stretched rows above ``Zmax``."""

    def __init__(self, k0, dy, Ny, dz, Nz, dx, ncap=20, n2=None, pade=PADE22,
                 Zs=0.0, atten_neper=12.0, terrain="staircase"):
        self.k0 = float(k0)
        self.dy = float(dy); self.Ny = int(Ny)
        self.dz = float(dz); self.Nz_phys = int(Nz); self.ncap = int(ncap)
        self.Nz = self.Nz_phys + self.ncap
        self.dx = float(dx); self.h = self.k0 * self.dx
        self.Zs = complex(Zs)
        #: ``"staircase"`` (nearest grid row) or ``"cutcell"`` sub-cell terrain.
        self.terrain = str(terrain)
        if self.terrain not in ("staircase", "cutcell"):
            raise ValueError("terrain must be 'staircase' or 'cutcell'")
        self.Dy = 1.0 / (self.k0 ** 2 * self.dy ** 2)
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)

        if n2 is None:
            n2 = np.ones(self.Nz_phys)
        n2 = np.asarray(n2, dtype=float)
        if n2.ndim == 1:
            n2 = n2 if n2.shape == (self.Nz_phys,) else np.resize(n2, self.Nz_phys)
            n2f = np.concatenate([n2, np.full(self.ncap, n2[-1])])
        else:
            if n2.shape != (self.Ny, self.Nz_phys):
                n2 = np.resize(n2, (self.Ny, self.Nz_phys))
            n2f = np.concatenate(
                [n2, np.repeat(n2[:, -1:], self.ncap, axis=1)], axis=1)
        self.n2 = n2f
        self.refr = refractivity_half(self.k0, self.dx, n2f)

        z = np.arange(self.Nz) * self.dz
        sigma = np.zeros(self.Nz)
        if self.ncap > 0:
            L = self.ncap * self.dz
            z0 = (self.Nz_phys - 1) * self.dz
            m = z > z0
            sigma[m] = (3.0 * atten_neper / L) * ((z[m] - z0) / L) ** 2
        self.s = 1.0 + 1j * sigma / self.k0
        s_half = np.empty(self.Nz, dtype=complex)
        s_half[:-1] = 0.5 * (self.s[:-1] + self.s[1:])
        s_half[-1] = self.s[-1]
        self.s_half = s_half
        self.sup = 1.0 / (self.s[:-1] * s_half[:-1] * self.dz ** 2)
        self.sub = 1.0 / (self.s[1:] * s_half[:-1] * self.dz ** 2)

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self._ab = [self._build_z(cL) for cL in self.cL]
        self._y = [self._build_y(cL) for cL in self.cL]

    # ------------------------------------------------------------------ #
    def _build_y(self, cL):
        Ny = self.Ny
        off = cL * self.Dy
        ab = np.zeros((3, Ny), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        return ab

    def _build_z(self, cL):
        Nz = self.Nz
        sup = cL * self.sup / self.k0 ** 2
        sub = cL * self.sub / self.k0 ** 2
        ab = np.zeros((3, Nz), dtype=complex)
        ab[0, 1:] = sup
        ab[2, :-1] = sub
        ab[1, 1:-1] = 1.0 - sup[:-1] - sub[1:]
        if abs(self.Zs) < 1e-15:
            ab[0, 1] = 0.0
            ab[1, 0] = 1.0
        else:
            ab[0, 1] = 2.0 * cL * self.Dz
            ab[1, 0] = (1.0 - 2.0 * cL * self.Dz
                        + 2j * cL * self.Dz * self.dz * self.k0 * self.Zs)
        ab[0, -1] = 0.0
        ab[2, -2] = 0.0
        ab[1, -1] = 1.0
        return ab

    # ------------------------------------------------------------------ #
    def initial_field(self, z_ant, waist_y, waist_z, theta_deg=0.0, y0=0.0):
        y = (np.arange(self.Ny) - self.Ny // 2) * self.dy
        z = np.arange(self.Nz_phys) * self.dz
        Y, Z = np.meshgrid(y, z, indexing="ij")
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = (np.exp(-((Y - y0) / waist_y) ** 2 - ((Z - z_ant) / waist_z) ** 2)
             * np.exp(1j * kz * Z)).astype(complex)
        u = np.concatenate([u, np.zeros((self.Ny, self.ncap), dtype=complex)], axis=1)
        return self.apply_lower(u)

    def apply_lower(self, u):
        if abs(self.Zs) < 1e-15:
            u[:, 0] = 0.0
        else:
            u[:, 0] = u[:, 1] / (1.0 - 1j * self.dz * self.k0 * self.Zs)
        return u

    def _rhs_y(self, u, cR):
        off = cR * self.Dy
        rhs = np.empty_like(u)
        rhs[1:-1, :] = u[1:-1, :] + off * (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :])
        rhs[0, :] = u[0, :] + off * (u[1, :] - 2.0 * u[0, :])
        rhs[-1, :] = u[-1, :] + off * (u[-2, :] - 2.0 * u[-1, :])
        return rhs

    def _rhs_z(self, u, cR):
        sup = cR * self.sup / self.k0 ** 2
        sub = cR * self.sub / self.k0 ** 2
        rhs = np.empty_like(u)
        rhs[:, 1:-1] = (u[:, 1:-1]
                        + sup[None, :-1] * (u[:, 2:] - u[:, 1:-1])
                        + sub[None, 1:] * (u[:, :-2] - u[:, 1:-1]))
        if abs(self.Zs) < 1e-15:
            rhs[:, 0] = 0.0
        else:
            off = cR * self.Dz
            rhs[:, 0] = u[:, 0] + off * (2.0 * u[:, 1]
                                         + (-2.0 + 2j * self.dz * self.k0 * self.Zs) * u[:, 0])
        rhs[:, -1] = 0.0
        return rhs

    # ------------------------------------------------------------------ #
    # optional terrain: the cap rows are untouched; the surface is an
    # interior row of the physical part of the vertical sweep.
    # ------------------------------------------------------------------ #
    def _patch_terrain(self, ab, iz_h):
        """Replace interior row ``iz_h`` by the PEC (Dirichlet) terrain row."""
        ab[0, iz_h + 1] = 0.0
        ab[2, iz_h - 1] = 0.0
        ab[1, iz_h] = 1.0
        ab[0, iz_h] = 0.0

    def _rhs_z_terrain(self, u, sup, sub, iz_h):
        Nz = self.Nz
        rhs = np.empty(Nz, dtype=complex)
        rhs[1:-1] = (u[1:-1]
                     + sup[:-1] * (u[2:] - u[1:-1])
                     + sub[1:] * (u[:-2] - u[1:-1]))
        rhs[0] = 0.0
        rhs[-1] = 0.0
        if 0 < iz_h < self.Nz - 1:
            rhs[iz_h] = 0.0
        return rhs

    def _patch_cutcell(self, ab, cL, i, theta):
        """Row ``i`` Dirichlet plus the sub-cell row ``i+1`` (tridiagonal)."""
        off = cL * self.Dz               # physical region (s = 1)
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

    def step(self, u, terrain_h=None):
        """One range step; ``terrain_h`` is ``None``, a scalar, or per line."""
        h_arr = self._terrain_row(terrain_h)
        iz_arr = None
        cells = None
        if h_arr is not None and self.terrain == "cutcell":
            cells = surface_cells(h_arr, self.dz, self.Nz_phys - 3)
        elif h_arr is not None:
            iz_arr = self._terrain_iz(h_arr)
        u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
        for j in range(len(self.cL)):
            u = solve_banded((1, 1), self._y[j], self._rhs_y(u, self.cR[j]))
            if h_arr is None:
                u = solve_banded((1, 1), self._ab[j],
                                 self._rhs_z(u, self.cR[j]).T).T
            else:
                supR = self.cR[j] * self.sup / self.k0 ** 2
                subR = self.cR[j] * self.sub / self.k0 ** 2
                out = np.empty_like(u)
                for iy in range(self.Ny):
                    ab = self._ab[j].copy()
                    if cells is not None:
                        i_h, th = int(cells[0][iy]), float(cells[1][iy])
                    else:
                        i_h, th = int(iz_arr[iy]), 0.0
                    if th == 0.0:
                        iz_h = i_h
                        if 0 < iz_h < self.Nz - 1:
                            self._patch_terrain(ab, iz_h)
                        out[iy, :] = solve_banded(
                            (1, 1), ab,
                            self._rhs_z_terrain(u[iy, :], supR, subR, iz_h))
                    else:
                        self._patch_cutcell(ab, self.cL[j], i_h, th)
                        rhs = self._rhs_z_terrain(
                            u[iy, :], supR, subR, -1)   # standard, no extra row
                        rhs[i_h] = 0.0
                        rhs[i_h + 1] = self._rhs_z_cutcell(
                            u[iy, :], self.cR[j], i_h, th)
                        out[iy, :] = solve_banded((1, 1), ab, rhs)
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

    def run(self, u0, nsteps, save_every=1, store=False, iy=None, terrain_h=None):
        u = u0.copy()
        for n in range(nsteps):
            th = None if terrain_h is None else terrain_h[n]
            u = self.step(u, terrain_h=th)
        return u[:, :self.Nz_phys]
