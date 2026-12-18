# -*- coding: utf-8 -*-
"""Split-step Fourier reference solution (exact spectral diffraction)."""

from __future__ import annotations

import numpy as np

from .pade import refractivity_half
from .atmosphere import profile_n2


class SSFT:
    r"""Split-step Fourier marcher on a (y,z) plane or a single z line.

    Diffraction is exact in the spectral domain,

        ``exp(i dx (sqrt(k0^2 - ky^2 - kz^2) - k0))``

    with the branch ``Im sqrt >= 0`` (evanescent decay, upward radiation
    leaving the domain).  A ``cos^2`` taper over the top ``ntaper`` rows
    absorbs the outgoing energy so that the periodic FFT does not wrap it
    around; with ``ntaper`` large enough the reference is anechoic to better
    than -80 dB, which is what the finite-difference runs are compared with.
    """

    def __init__(self, k0, dz, Nz, dx, n2=None, Ny=1, dy=5.0, Zs=0.0,
                 ntaper=100, both_full_refr=False, mirror=False, n2x=None):
        self.k0 = float(k0); self.dz = float(dz); self.Nz = int(Nz)
        self.dx = float(dx); self.Ny = int(Ny); self.dy = float(dy)
        self.Zs = None if Zs is None else complex(Zs)
        self.mirror = bool(mirror)
        self.both_full_refr = bool(both_full_refr)
        if n2 is None:
            n2 = np.ones(self.Nz)
        n2 = np.asarray(n2, dtype=float)
        #: 1-D (z,) or 2-D (Ny, Nz); the latter allows a y-varying medium.
        if n2.ndim == 1:
            n2 = n2 if n2.shape == (self.Nz,) else np.resize(n2, self.Nz)
        elif n2.shape != (self.Ny, self.Nz):
            n2 = np.resize(n2, (self.Ny, self.Nz))
        self.n2 = n2
        self.refr = refractivity_half(self.k0, self.dx, n2, both_full=both_full_refr)
        self.n2x = n2x
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

        kz = 2.0 * np.pi * np.fft.fftfreq(self.Nz, d=self.dz)
        if self.Ny > 1:
            ky = 2.0 * np.pi * np.fft.fftfreq(self.Ny, d=self.dy)
            KSQ = (self.k0 ** 2 - ky[:, None] ** 2 - kz[None, :] ** 2)
        else:
            KSQ = self.k0 ** 2 - kz ** 2
        self.prop = np.exp(1j * self.dx * (np.sqrt(KSQ + 0j) - self.k0))

        self.taper = np.ones(self.Nz)
        nt = min(int(ntaper), self.Nz // 4)
        if nt > 0:
            ramp = np.linspace(0.0, 1.0, nt)
            self.taper[-nt:] = np.cos(0.5 * np.pi * ramp) ** 2

    def step(self, u):
        if self.n2x is not None:
            self.refr = self._refr_at((self._step_i + 0.5) * self.dx)
            self._step_i += 1
        if self.Ny > 1:
            u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
            u = np.fft.ifft2(np.fft.fft2(u) * self.prop)
            u = u * (self.refr if self.refr.ndim == 2 else self.refr[None, :])
            u = u * self.taper[None, :]
            if self.Zs is not None:
                if abs(self.Zs) < 1e-15:
                    u[:, 0] = 0.0
                else:
                    u[:, 0] = u[:, 1] / (1.0 - 1j * self.k0 * self.Zs * self.dz)
        else:
            u = u * self.refr
            u = np.fft.ifft(np.fft.fft(u) * self.prop)
            u = u * self.refr
            u = u * self.taper
            if self.Zs is not None:
                if abs(self.Zs) < 1e-15:
                    u[0] = 0.0
                else:
                    u[0] = u[1] / (1.0 - 1j * self.k0 * self.Zs * self.dz)
        return u

    def run(self, u0, nsteps, save_every=1, store=False, iy=None):
        self.reset()
        u = u0.copy()
        hist = []
        if store:
            hist.append((np.abs(u[iy, :]) if (iy is not None and self.Ny > 1)
                         else np.abs(u)).astype(np.float32))
        for n in range(nsteps):
            u = self.step(u)
            if store and (n + 1) % save_every == 0:
                hist.append((np.abs(u[iy, :]) if (iy is not None and self.Ny > 1)
                             else np.abs(u)).astype(np.float32))
        return u, hist

    # ------------------------------------------------------------------ #
    def _refr_at(self, x):
        n2 = profile_n2(self.n2x, x, self.Nz)
        return refractivity_half(self.k0, self.dx, n2,
                                 both_full=self.both_full_refr)

    def reset(self):
        self._step_i = 0
        if self.n2x is not None:
            self.refr = self._refr_at(0.5 * self.dx)

class SSFTDirichlet:
    r"""Split-step Fourier reference with an *exact* PEC at ``z = 0``.

    The single-domain SSFT has to project ``u[0] = 0`` after every step, which
    removes a little energy each step and biases long ducted runs.  Here the
    field is odd-extended to ``[-Zmax, Zmax]``; the odd symmetry keeps the node
    at ``z = 0`` exactly, so no projection is needed and the march is unitary
    apart from the absorbing taper at both ends of the doubled domain.
    """

    def __init__(self, k0, dz, Nz, dx, n2=None, ntaper=100, both_full_refr=False,
                 Ny=1, dy=5.0, n2x=None):
        self.Nz = int(Nz); self.Ny = int(Ny); self.dy = float(dy)
        self.both_full_refr = bool(both_full_refr)
        self.n2x = n2x
        self._step_i = 0
        if n2 is None:
            n2 = np.ones(self.Nz)
        n2 = np.asarray(n2, dtype=float)
        if n2.ndim == 2 and n2.shape != (self.Ny, self.Nz):
            n2 = np.resize(n2, (self.Ny, self.Nz))
        if n2.ndim == 2:
            n2p = np.concatenate([n2, n2[:, -1:]], axis=1)
        else:
            n2p = np.concatenate([n2, n2[-1:]])
        idx = np.abs(np.arange(2 * self.Nz + 1) - self.Nz)
        n2c = n2p[:, idx] if n2p.ndim == 2 else n2p[idx]
        self.core = SSFT(k0, dz, 2 * self.Nz + 1, dx, n2=n2c, Ny=self.Ny,
                         dy=self.dy, Zs=None, ntaper=0, both_full_refr=both_full_refr)
        nt = min(int(ntaper), self.Nz // 4)
        tap = np.ones(2 * self.Nz + 1)
        if nt > 0:
            ramp = np.linspace(0.0, 1.0, nt)
            w = np.cos(0.5 * np.pi * ramp) ** 2
            tap[:nt] = w[::-1]
            tap[-nt:] = w
        self.core.taper = tap
        if self.n2x is not None:
            self.core.refr = self._core_refr(0.5 * self.core.dx)

    # ------------------------------------------------------------------ #
    def _core_refr(self, x):
        """Range-dependent half step on the odd-extended (doubled) grid."""
        n2 = profile_n2(self.n2x, x, self.Nz)
        if np.asarray(n2).ndim == 2:
            n2p = np.concatenate([n2, n2[:, -1:]], axis=1)
        else:
            n2p = np.concatenate([n2, n2[-1:]])
        idx = np.abs(np.arange(2 * self.Nz + 1) - self.Nz)
        n2c = n2p[:, idx] if n2p.ndim == 2 else n2p[idx]
        return refractivity_half(self.core.k0, self.core.dx, n2c,
                                 both_full=self.both_full_refr)

    def reset(self):
        self._step_i = 0
        if self.n2x is not None:
            self.core.refr = self._core_refr(0.5 * self.core.dx)

    def extend(self, u):
        idx = np.arange(2 * self.Nz + 1) - self.Nz
        if u.ndim == 1:
            up = np.concatenate([u, u[-1:]])
            return np.where(idx >= 0, up[np.abs(idx)], -up[np.abs(idx)]).astype(complex)
        up = np.concatenate([u, u[:, -1:]], axis=1)
        return np.where(idx[None, :] >= 0, up[:, np.abs(idx)],
                        -up[:, np.abs(idx)]).astype(complex)

    def step(self, u_full):
        if self.n2x is not None:
            self.core.refr = self._core_refr(
                (self._step_i + 0.5) * self.core.dx)
            self._step_i += 1
        return self.core.step(u_full)

    def run(self, u0, nsteps, save_every=1, store=False, iy=None):
        self.reset()
        uf = self.extend(u0)
        hist = []
        if store:
            hist.append(np.abs(uf[..., self.Nz:2 * self.Nz]).astype(np.float32))
        for n in range(nsteps):
            uf = self.step(uf)
            if store and (n + 1) % save_every == 0:
                hist.append(np.abs(uf[..., self.Nz:2 * self.Nz]).astype(np.float32))
        if uf.ndim == 1:
            return uf[self.Nz:2 * self.Nz], hist
        return uf[:, self.Nz:2 * self.Nz], hist
