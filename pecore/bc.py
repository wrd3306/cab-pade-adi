# -*- coding: utf-8 -*-
"""Upper-boundary (radiation) conditions applied through a ghost row.

All conditions share the same discrete form

    psi_{N+1} = psi_{N-1} + 2 dz * q ,      q = i * alpha * psi_N

so that the last tridiagonal row of the z sweep is

    [2 gamma] psi_{N-1} + [1 - 2 gamma + 2 gamma dz i alpha] psi_N = RHS ,

with ``gamma = c_L / (k0^2 dz^2)`` for the current Cayley pole.  The condition
changes only through ``alpha``:

``robin``    alpha = k0                      (first order, the published row)
``adaptive`` alpha estimated from the field   (local vertical wavenumber)
``spectral`` alpha = sqrt(k0^2 - k_y^2)       (exact in the cross-range
                                               wavenumber, FFT along y)

The *exact* outgoing condition for a mode of vertical wavenumber ``k_z`` is
``alpha = k_z``.  ``robin`` gets this right only for a wave travelling straight
up; ``spectral`` gets it right only when the mode carries no range wavenumber
(``k_x = 0``); ``adaptive`` estimates ``k_z`` directly from the two top rows.
"""

from __future__ import annotations

import numpy as np


class TopBC:
    """Ghost-row radiation condition with a selectable ``alpha`` rule."""

    def __init__(self, kind: str = "robin", k0: float = 1.0, alpha0=None,
                 dy: float = 1.0, Ny: int = 1, relax: float = 1.0,
                 eps_rel: float = 1e-8, verbose: bool = False):
        self.kind = kind
        self.k0 = float(k0)
        self.alpha0 = complex(k0 if alpha0 is None else alpha0)
        self.dy = float(dy)
        self.Ny = int(Ny)
        self.relax = float(relax)
        self.eps_rel = float(eps_rel)
        self.verbose = verbose
        if kind == "spectral":
            #: transverse wavenumbers of the (periodic) y grid
            self.ky = 2.0 * np.pi * np.fft.fftfreq(self.Ny, d=self.dy)
            x = self.ky / self.k0
            self.alpha_hat = np.sqrt(np.maximum(1.0 - x ** 2, 0.0)
                                    + 0j) * self.k0
        self._alpha = None          # (Ny,) complex, last estimate
        self.history = []

    # ------------------------------------------------------------------ #
    def reset(self):
        self._alpha = None
        self.history = []

    def update(self, u: np.ndarray, dz: float):
        """Refresh the ``alpha`` estimate from the field ``u`` (Ny, Nz)."""
        if self.kind in ("robin", "spectral"):
            return
        top = u[:, -1]
        prev = u[:, -2]
        den = dz * top
        scale = np.max(np.abs(top)) if top.size else 1.0
        eps = 1e-30 + self.eps_rel * (scale + 1e-30)
        alpha = -1j * (top - prev) / (den + eps)
        re = np.clip(alpha.real, 0.0, self.k0)
        im = np.maximum(alpha.imag, 0.0)
        new = re + 1j * im
        if self._alpha is None or self.relax >= 1.0:
            self._alpha = new
        else:
            self._alpha = (1.0 - self.relax) * self._alpha + self.relax * new
        self.history.append(self._alpha.copy())

    # ------------------------------------------------------------------ #
    def alpha_diag(self, Ny: int):
        """Implicit diagonal ``alpha`` (Ny,) or scalar, or ``None``."""
        if self.kind == "robin":
            return np.full(Ny, self.alpha0, dtype=complex)
        if self.kind == "adaptive":
            if self._alpha is None:
                return np.full(Ny, self.alpha0, dtype=complex)
            return self._alpha
        return None

    def q_explicit(self, u: np.ndarray):
        """Explicit ``q = i alpha psi_N`` for operator-valued conditions."""
        if self.kind != "spectral":
            return None
        top = u[:, -1]
        out = np.fft.ifft(self.alpha_hat * np.fft.fft(top))
        return 1j * out
