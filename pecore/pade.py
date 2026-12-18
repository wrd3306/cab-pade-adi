# -*- coding: utf-8 -*-
"""Padé / Cayley machinery, refractivity split step, and analytic reflection laws.

Conventions
-----------
* time harmonic ``exp(-i omega t)``; reduced field ``psi = u exp(-i k0 x)``
* range step ``dx``; ``h = k0 dx``
* diffraction operator ``L = k0^-2 (d_y^2 + d_z^2)``
* Collins split-step Padé: ``sqrt(1+L) ~ 1 + sum_j a_j L / (1 + b_j L)``
  and each pole is marched by a Cayley step with
  ``cL_j = b_j - i h a_j / 2``, ``cR_j = b_j + i h a_j / 2``.

Refractivity split step
-----------------------
The one-way equation is ``d psi/dx = i k0 (sqrt(1+Q) - 1) psi`` with
``Q = L + (n^2 - 1)``.  For constant ``n`` this gives the exact envelope
``psi ~ exp(i k0 (n-1) x)``, and the narrow-angle form of the same phase is
``exp(i k0 (n^2-1) x / 2)``.  A Strang split therefore uses **two** half steps
of ``exp(i k0 dx (n^2-1)/4)`` around the diffraction step.  Using
``exp(i k0 dx (n^2-1)/2)`` at *both* ends doubles the refraction phase; that
error is the subject of ``exp1_halfstep``.
"""

from __future__ import annotations

import numpy as np

#: Collins [2/2] Padé of sqrt(1+L) (partial fractions, b_j > 0).
PADE22 = ((0.361803, 0.138197), (0.095492, 0.654508))
#: Narrow-angle Taylor pole: sqrt(1+L) ~ 1 + L/2.
NARROW = ((0.5,), (0.0,))

A_PADE22 = np.array(PADE22[0])
B_PADE22 = np.array(PADE22[1])


def cayley(h: float, a: float, b: float) -> tuple[complex, complex]:
    """Return ``(cL, cR)`` for one Cayley pole."""
    return b - 0.5j * h * a, b + 0.5j * h * a


def poles(h: float, pade=PADE22) -> tuple[list[complex], list[complex]]:
    """Vectorised ``(cL_list, cR_list)`` for a Padé family."""
    a, b = pade
    cL = [bj - 0.5j * h * aj for aj, bj in zip(a, b)]
    cR = [bj + 0.5j * h * aj for aj, bj in zip(a, b)]
    return cL, cR


def refractivity_half(k0: float, dx: float, n2: np.ndarray, both_full: bool = False):
    r"""Strang half-step phase factor for the refractivity potential.

    Parameters
    ----------
    both_full : bool
        ``True`` applies ``exp(i k0 dx (n^2-1)/2)`` at both ends of the step,
        i.e. twice the correct phase.  The default ``False`` is the Strang
        half step.  The option exists so that the two compositions can be
        compared in ``exp1_halfstep``.
    """
    if both_full:
        return np.exp(0.5j * k0 * dx * (n2 - 1.0))
    return np.exp(0.25j * k0 * dx * (n2 - 1.0))


# --------------------------------------------------------------------------
# Analytic reflection laws for the ghost-point radiation condition
# --------------------------------------------------------------------------
def reflection_first_order(theta_deg, alpha_over_k0: float = 1.0):
    r"""``R = |(alpha - k_z)/(alpha + k_z)|`` with ``k_z = k0 sin(theta)``."""
    s = np.sin(np.deg2rad(theta_deg))
    a = alpha_over_k0
    return np.abs((a - s) / (a + s))


def reflection_from_alpha(theta_deg, alpha_over_k0):
    r"""Reflection for an angle-dependent ``alpha`` given as ``alpha/k0 (sin theta)``."""
    s = np.sin(np.deg2rad(theta_deg))
    c = np.cos(np.deg2rad(theta_deg))
    a = np.asarray(alpha_over_k0(s) if callable(alpha_over_k0) else alpha_over_k0)
    return np.abs((a - c) / (a + c))


def alpha_azimuthal(ky_over_k0):
    r"""Mode-dependent vertical wavenumber ``alpha = k0 sqrt(1 - (k_y/k0)^2)``."""
    x = np.asarray(ky_over_k0, dtype=float)
    return np.sqrt(np.maximum(1.0 - x ** 2, 0.0) + 0j)


def alpha_taylor2(ky_over_k0, kz_over_k0=0.0):
    r"""Second-order (Engquist-Majda) tangential approximation of ``k_z``.

    ``k_z ~ k0 (1 - (k_y^2 + k_z^2)/(2 k0^2))`` evaluated at the local
    vertical wavenumber ``k_z``.
    """
    x = np.asarray(ky_over_k0, dtype=float)
    z = np.asarray(kz_over_k0, dtype=float)
    return np.sqrt(np.maximum(1.0 - x ** 2 - z ** 2, 0.0) + 0j)
