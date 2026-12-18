# -*- coding: utf-8 -*-
"""Finite-difference split-step PE marchers (2-D and 3-D) with pluggable
upper radiation conditions.

Both marchers implement the same Collins split-step Padé scheme

    u^{n+1} = R_{dx/2} D_{dx}[L] R_{dx/2} u^n ,
    R_{dx/2} = exp(i k0 dx (n^2-1)/4)          (Strang half step)
    D_{dx}[L] = prod_j (1 + c_R^{(j)} L)(1 + c_L^{(j)} L)^{-1}

with ``L = k0^-2 (d_y^2 + d_z^2)`` discretised by centred differences and the
Peaceman-Rachford ADI splitting ``(1+cL L_y)(1+cL L_z)`` per pole.

The upper boundary is supplied by :class:`pecore.bc.TopBC`; the lower boundary
is PEC (``u=0``) or a Leontovich impedance ghost row.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .bc import TopBC
from .pade import NARROW, PADE22, refractivity_half
from .atmosphere import profile_n2
from .terrain import cutcell_weights, surface_cells


# --------------------------------------------------------------------------
def gaussian_field(Y, Z, ky0, kz0, wy, wz, y0=0.0, z0=0.0):
    """Tilted Gaussian beam on the envelope grid."""
    return (np.exp(-((Y - y0) / wy) ** 2 - ((Z - z0) / wz) ** 2)
            * np.exp(1j * (ky0 * Y + kz0 * Z))).astype(complex)


class PE2D:
    """Two-dimensional (x,z) marcher on a single vertical line."""

    def __init__(self, k0, dz, Nz, dx, n2=None, pade=PADE22, top="robin",
                 alpha0=None, Zs=0.0, both_full_refr=False, n2x=None,
                 legacy_ghost=False):
        self.k0 = float(k0)
        self.dz = float(dz)
        self.Nz = int(Nz)
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)
        self.Zs = complex(Zs)
        self.both_full_refr = bool(both_full_refr)
        #: ``True`` selects the zeroed-coupling banded storage of the ghost
        #: row, which sets A[N-2,N-1] = 0 and makes the row unstable on the
        #: resolved grids.  The default is the canonical assembly (``_patch``).
        self.legacy_ghost = bool(legacy_ghost)

        if n2 is None:
            n2 = np.ones(self.Nz)
        n2 = np.asarray(n2, dtype=float)
        #: 1-D (z,) for a y-invariant medium or 2-D (Ny, Nz) for a
        #: cross-range-varying medium (e.g. a finite-width duct).
        if n2.ndim == 1:
            n2 = n2 if n2.shape == (self.Nz,) else np.resize(n2, self.Nz)
        elif n2.shape != (self.Ny, self.Nz):
            n2 = np.resize(n2, (self.Ny, self.Nz))
        self.n2 = n2
        self.refr = refractivity_half(self.k0, self.dx, self.n2, both_full=self.both_full_refr)
        self.n2x = n2x
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]

        self.bc = TopBC(top, k0=self.k0, alpha0=alpha0, Ny=1, dy=1.0)
        self._templates = [self._template(cL) for cL in self.cL]

    # ------------------------------------------------------------------ #
    def _refr_at(self, x):
        """Strang half step for the range-dependent profile at range ``x``."""
        n2 = profile_n2(self.n2x, x, self.Nz)
        return refractivity_half(self.k0, self.dx, n2,
                                 both_full=self.both_full_refr)

    def reset(self):
        """Restart the range counter (needed for a new march with ``n2x``)."""
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

    # ------------------------------------------------------------------ #
    def _template(self, cL):
        Nz = self.Nz
        off = cL * self.Dz
        ab = np.zeros((3, Nz), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        return ab

    def _patch(self, ab, cL, alpha):
        """Patch the two boundary rows of a banded z matrix."""
        off = cL * self.Dz
        Nz = self.Nz
        # upper ghost row
        # ``ab[0, Nz-1]`` stores A[Nz-2, Nz-1], the coupling of the row below
        # the top row to the top row.  It must stay ``off``; zeroing it
        # decouples the top row from the interior and makes the row unstable.
        if self.legacy_ghost:
            ab[0, -1] = 0.0
        ab[2, -2] = 2.0 * off
        ab[1, -1] = 1.0 - 2.0 * off + 2j * off * self.dz * alpha
        # lower row
        if abs(self.Zs) < 1e-15:
            ab[0, 1] = 0.0
            ab[2, 0] = 0.0
            ab[1, 0] = 1.0
        else:
            ab[0, 1] = 2.0 * off
            ab[2, 0] = 0.0
            ab[1, 0] = 1.0 - 2.0 * off + 2j * off * self.dz * self.k0 * self.Zs
        return ab

    def _rhs(self, u, cR, alpha, q=None):
        off = cR * self.Dz
        rhs = np.empty_like(u)
        rhs[1:-1] = u[1:-1] + off * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        rhs[0] = u[0] + off * (2.0 * u[1]
                               + (-2.0 + 2j * self.dz * self.k0 * self.Zs) * u[0]) \
            if abs(self.Zs) >= 1e-15 else 0.0
        if q is None:
            rhs[-1] = u[-1] + off * (2.0 * u[-2] + (-2.0 + 2j * self.dz * alpha) * u[-1])
        else:
            rhs[-1] = u[-1] + off * (2.0 * u[-2] - 2.0 * u[-1]) + 2.0 * off * self.dz * q
        return rhs

    # ------------------------------------------------------------------ #
    def initial_field(self, z, z_ant, waist, theta_deg=0.0):
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = gaussian_field(np.zeros_like(z), z, 0.0, kz, 1.0, waist, z0=z_ant)
        return self.apply_lower(u)

    def apply_lower(self, u):
        if abs(self.Zs) < 1e-15:
            u[0] = 0.0
        else:
            u[0] = u[1] / (1.0 - 1j * self.dz * self.k0 * self.Zs)
        return u

    def step(self, u):
        if self.n2x is not None:
            self.refr = self._refr_at((self._step_i + 0.5) * self.dx)
            self._step_i += 1
        u = u * self.refr
        for j in range(len(self.cL)):
            self.bc.update(u.reshape(1, -1), self.dz)
            alpha = self.bc.alpha_diag(1)
            a = alpha[0]
            q = self.bc.q_explicit(u.reshape(1, -1))
            ab = self._patch(self._templates[j].copy(), self.cL[j], a)
            rhs = self._rhs(u, self.cR[j], a, None if q is None else q[0])
            u = solve_banded((1, 1), ab, rhs)
        u = u * self.refr
        return u

    def run(self, u0, nsteps, save_every=1, store=True):
        if self.n2x is not None:
            self.reset()
        u = u0.copy()
        hist = [u.copy()] if store else []
        for n in range(nsteps):
            u = self.step(u)
            if store and (n + 1) % save_every == 0:
                hist.append(u.copy())
        return u, hist


class PE3D:
    """Three-dimensional (x,y,z) ADI marcher."""

    def __init__(self, k0, dy, Ny, dz, Nz, dx, n2=None, pade=PADE22,
                 top="robin", alpha0=None, Zs=0.0, both_full_refr=False,
                 n2x=None, terrain="staircase", legacy_ghost=False):
        self.k0 = float(k0)
        self.dy = float(dy); self.Ny = int(Ny)
        self.dz = float(dz); self.Nz = int(Nz)
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Dy = 1.0 / (self.k0 ** 2 * self.dy ** 2)
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)
        self.Zs = complex(Zs)
        self.both_full_refr = bool(both_full_refr)
        self.legacy_ghost = bool(legacy_ghost)
        #: ``"staircase"`` (surface on the nearest grid row) or
        #: ``"cutcell"`` (sub-cell Dirichlet; see :mod:`pecore.terrain`).
        self.terrain = str(terrain)
        if self.terrain not in ("staircase", "cutcell"):
            raise ValueError("terrain must be 'staircase' or 'cutcell'")

        n2 = np.ones(self.Nz) if n2 is None else np.asarray(n2, dtype=float)
        self.n2 = n2 if n2.shape == (self.Nz,) else np.resize(n2, self.Nz)
        self.refr = refractivity_half(self.k0, self.dx, self.n2, both_full=self.both_full_refr)
        self.n2x = n2x
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

        a, b = pade
        self.cL = [bj - 0.5j * self.h * aj for aj, bj in zip(a, b)]
        self.cR = [bj + 0.5j * self.h * aj for aj, bj in zip(a, b)]

        self.bc = TopBC(top, k0=self.k0, alpha0=alpha0, Ny=self.Ny, dy=self.dy)
        self._zy = [self._template_y(cL) for cL in self.cL]
        self._zz = [self._template_z(cL) for cL in self.cL]

    # ------------------------------------------------------------------ #
    def _refr_at(self, x):
        """Strang half step for the range-dependent profile at range ``x``."""
        n2 = profile_n2(self.n2x, x, self.Nz)
        return refractivity_half(self.k0, self.dx, n2,
                                 both_full=self.both_full_refr)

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

    def _template_z(self, cL):
        Nz = self.Nz
        off = cL * self.Dz
        ab = np.zeros((3, Nz), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        # Keep A[Nz-2, Nz-1] = off (see ``PE2D._patch``); the zeroed-coupling
        # storage set it to zero and decoupled the top row.
        if self.legacy_ghost:
            ab[0, -1] = 0.0
        ab[2, -2] = 2.0 * off
        ab[1, -1] = 1.0 - 2.0 * off
        return ab

    def _patch_lower(self, ab, cL):
        off = cL * self.Dz
        if abs(self.Zs) < 1e-15:
            ab[0, 1] = 0.0; ab[2, 0] = 0.0; ab[1, 0] = 1.0
        else:
            ab[0, 1] = 2.0 * off
            ab[2, 0] = 0.0
            ab[1, 0] = 1.0 - 2.0 * off + 2j * off * self.dz * self.k0 * self.Zs

    def _patch_terrain(self, ab, cL, iz_h):
        """Replace interior row ``iz_h`` by the PEC (Dirichlet) terrain row.

        The surface uses the same pressure-release condition ``psi = 0`` as the
        flat lower boundary, so a constant raise of the surface reduces exactly
        to the same march on a shorter grid.  Row ``iz_h - 1`` is decoupled
        from the surface; everything below is zeroed after the sweep.
        """
        ab[0, iz_h + 1] = 0.0        # A[iz_h, iz_h+1]
        ab[2, iz_h - 1] = 0.0        # A[iz_h, iz_h-1]
        ab[1, iz_h] = 1.0            # A[iz_h, iz_h]
        ab[0, iz_h] = 0.0            # A[iz_h-1, iz_h]

    def _patch_cutcell(self, ab, cL, i, theta):
        """Row ``i`` Dirichlet plus the sub-cell row ``i+1`` (see terrain.py)."""
        off = cL * self.Dz
        diag, up = cutcell_weights(theta)
        # row i: psi_i = 0 and decoupled from everything
        if i > 0:
            ab[2, i - 1] = 0.0       # A[i, i-1]
            ab[0, i] = 0.0           # A[i-1, i]
        ab[1, i] = 1.0               # A[i, i]
        ab[0, i + 1] = 0.0           # A[i, i+1]
        # row i+1: non-uniform (cut-cell) second difference
        ab[2, i] = 0.0               # A[i+1, i]
        ab[1, i + 1] = 1.0 + off * diag
        ab[0, i + 2] = off * up      # A[i+1, i+2]

    def _rhs_z_cutcell(self, u_mid, cR, i, theta):
        """Explicit side of the cut-cell row ``i+1`` (same stencil as the matrix)."""
        diag, up = cutcell_weights(theta)
        return (u_mid[i + 1]
                + cR * self.Dz * (diag * u_mid[i + 1] + up * u_mid[i + 2]))

    # ------------------------------------------------------------------ #
    def initial_field(self, z_ant, waist_y, waist_z, theta_deg=0.0, y0=0.0):
        y = (np.arange(self.Ny) - self.Ny // 2) * self.dy
        z = np.arange(self.Nz) * self.dz
        Y, Z = np.meshgrid(y, z, indexing="ij")
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = gaussian_field(Y, Z, 0.0, kz, waist_y, waist_z, y0=y0, z0=z_ant)
        return self.apply_lower(u)

    def apply_lower(self, u):
        if abs(self.Zs) < 1e-15:
            u[:, 0] = 0.0
        else:
            u[:, 0] = u[:, 1] / (1.0 - 1j * self.dz * self.k0 * self.Zs)
        return u

    def step(self, u, terrain_h=None):
        """Advance one range step.

        ``terrain_h`` is an optional surface height (metres): a scalar, or one
        value per cross-range line.  ``None`` (the default) reproduces the flat
        PEC/impedance march bit-exactly.  With terrain the surface is a
        Dirichlet-type PEC row at the nearest grid row and the field below the
        surface is masked (terrain masking; no coordinate shift is applied).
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
            self._j = j
            # ---- y sweep ----
            u_star = solve_banded((1, 1), self._zy[j], self._rhs_y(u, self.cR[j]))
            # ---- boundary update (lagged, uses the field at this sub-step) ----
            self.bc.update(u_star, self.dz)
            alpha = self.bc.alpha_diag(self.Ny)
            q = self.bc.q_explicit(u_star)
            # ---- z sweep ----
            u_out = np.empty_like(u_star)
            for iy in range(self.Ny):
                ab = self._zz[j].copy()
                self._patch_lower(ab, self.cL[j])
                if h_arr is None:
                    if q is None:
                        ab[1, -1] = (1.0 - 2.0 * (self.cL[j] * self.Dz)
                                     + 2j * (self.cL[j] * self.Dz) * self.dz * alpha[iy])
                        rhs = self._rhs_z(u_star[iy, :], self.cR[j], alpha[iy], None)
                    else:
                        rhs = self._rhs_z(u_star[iy, :], self.cR[j], 0.0, q[iy])
                else:
                    if cells is not None:
                        i_h, th = int(cells[0][iy]), float(cells[1][iy])
                    else:
                        i_h, th = int(iz_arr[iy]), 0.0
                    if th == 0.0:
                        # staircase (bit-identical path)
                        iz_h = i_h
                        if 0 < iz_h < self.Nz - 1:
                            self._patch_terrain(ab, self.cL[j], iz_h)
                        # the lower PEC row is always Dirichlet, also when the
                        # terrain surface lies on row 0 (flat case)
                        ab[0, 0] = 0.0; ab[2, 0] = 0.0; ab[1, 0] = 1.0
                        if q is None:
                            ab[1, -1] = (1.0 - 2.0 * (self.cL[j] * self.Dz)
                                         + 2j * (self.cL[j] * self.Dz) * self.dz * alpha[iy])
                            rhs = self._rhs_z(u_star[iy, :], self.cR[j], alpha[iy], None)
                        else:
                            rhs = self._rhs_z(u_star[iy, :], self.cR[j], 0.0, q[iy])
                        if 0 < iz_h < self.Nz - 1:
                            rhs[iz_h] = 0.0
                    else:
                        # sub-cell Dirichlet surface between rows i_h and i_h+1
                        self._patch_cutcell(ab, self.cL[j], i_h, th)
                        if i_h > 0:
                            ab[0, 0] = 0.0; ab[2, 0] = 0.0; ab[1, 0] = 1.0
                        if q is None:
                            ab[1, -1] = (1.0 - 2.0 * (self.cL[j] * self.Dz)
                                         + 2j * (self.cL[j] * self.Dz) * self.dz * alpha[iy])
                            rhs = self._rhs_z(u_star[iy, :], self.cR[j], alpha[iy], None)
                        else:
                            rhs = self._rhs_z(u_star[iy, :], self.cR[j], 0.0, q[iy])
                        rhs[i_h] = 0.0
                        rhs[i_h + 1] = self._rhs_z_cutcell(
                            u_star[iy, :], self.cR[j], i_h, th)
                u_out[iy, :] = solve_banded((1, 1), ab, rhs)
            u = u_out
        u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
        if cells is not None:
            u = self._apply_terrain_cutcell(u, cells)
        else:
            u = self._apply_terrain(u, h_arr, iz_arr)
        return u

    # ------------------------------------------------------------------ #
    # terrain helpers
    # ------------------------------------------------------------------ #
    def _terrain_row(self, terrain_h):
        """Normalise ``terrain_h`` to ``(Ny,)`` metres, or ``None`` for flat."""
        if terrain_h is None:
            return None
        h = np.atleast_1d(np.asarray(terrain_h, dtype=float)).ravel()
        if h.size == 1:
            h = np.full(self.Ny, h[0])
        elif h.size != self.Ny:
            raise ValueError(f"terrain_h has {h.size} values, expected 1 or {self.Ny}")
        return h

    def _terrain_iz(self, h_arr):
        """Surface row index: ``h/dz`` rounded to the nearest row, clamped inside."""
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

    def _apply_terrain_cutcell(self, u, cells):
        """Mask the rows at and below the sub-cell surface."""
        i_arr, th_arr = cells
        for iy in range(self.Ny):
            # a surface exactly on a row (theta = 0) takes the staircase path,
            # which leaves row i unmasked (it is the identity row)
            stop = int(i_arr[iy]) + (0 if th_arr[iy] == 0.0 else 1)
            u[iy, :stop] = 0.0
        return u

    def _rhs_z(self, u_mid, cR, alpha, q):
        Nz = self.Nz
        off = cR * self.Dz
        rhs = np.empty(Nz, dtype=complex)
        rhs[1:-1] = u_mid[1:-1] + off * (u_mid[2:] - 2.0 * u_mid[1:-1] + u_mid[:-2])
        if abs(self.Zs) < 1e-15:
            rhs[0] = 0.0
        else:
            rhs[0] = u_mid[0] + off * (2.0 * u_mid[1]
                                       + (-2.0 + 2j * self.dz * self.k0 * self.Zs) * u_mid[0])
        if q is None:
            rhs[-1] = u_mid[-1] + off * (2.0 * u_mid[-2]
                                         + (-2.0 + 2j * self.dz * alpha) * u_mid[-1])
        else:
            rhs[-1] = (u_mid[-1] + off * (2.0 * u_mid[-2] - 2.0 * u_mid[-1])
                       + 2.0 * off * self.dz * q)
        return rhs

    def run(self, u0, nsteps, save_every=1, store=True, iy=None):
        if self.n2x is not None:
            self.reset()
        u = u0.copy()
        hist = []
        if store:
            hist.append((np.abs(u[iy, :]) if iy is not None else np.abs(u)).copy())
        for n in range(nsteps):
            u = self.step(u)
            if store and (n + 1) % save_every == 0:
                hist.append((np.abs(u[iy, :]) if iy is not None else np.abs(u)).copy())
        return u, hist
