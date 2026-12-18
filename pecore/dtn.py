# -*- coding: utf-8 -*-
"""A calibrated scalar nonlocal (convolution) DtN upper boundary.

The nonlocal discrete transparent boundary conditions of Ehrhardt--Zisowsky
and Zebic-Le Hyaric are *matrix-valued* convolution conditions for the
split-step Pade scheme: the state of the p Pade factors is coupled, and the
Z-transform of the exterior half-space produces a p x p kernel.  This module
does not reproduce that matrix construction.  It implements the scalar
specialisation on one boundary row, calibrated to the discrete dispersion of
the two-pole scheme, so that the cost and reflection of a nonlocal row can be
measured against the local CAB on the same beam.

Construction
------------
For the full two-pole step the discrete dispersion is

    zeta(z) = prod_j (1 - c_R^(j) mu)/(1 - c_L^(j) mu),
    mu = (2 - z - z^{-1})/(k0 dz)^2,   z = exp(i k_z dz),

with |zeta| = 1 for propagating z-modes.  On the propagating branch
(k_z in [0, k0]) and on the evanescent branch (k_z = i kappa) we compute
``omega = arg zeta`` and the exact ghost-row admittance

    alpha(omega) = sin(k_z dz)/dz,      H(omega) = i alpha(omega).

The causal FIR kernel h_0..h_{K-1} is the least-squares fit

    sum_k h_k exp(-i omega k)  ~=  H(omega)

on the range-frequency band excited by the beam (by default
``omega in [-0.5, 0.05]``), with a ridge penalty on the coefficients.  In the
march the boundary row is the ghost row with the operator-valued q

    q^n = sum_{k=0}^{K-1} h_k psi_N^{n-k},

implemented in the two-pole split step.  K complex coefficients and K past
top-row values per pole are stored; the arithmetic per step is O(K), i.e.
O(N_steps) and O(N_steps^2) per line for a full-history convolution.

Limitations (measured in exp35): the scalar FIR is stable and gives about
-33 dB at 20-30 deg for the 10 m-waist beam, but it becomes unstable for a
wider beam at low elevation.  That is a failure of the scalar approximation,
not of the literature DTBC; a faithful matrix implementation was not
reproduced here.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .pade import PADE22


# --------------------------------------------------------------------------
def discrete_dispersion(k0, dz, dx, pade=PADE22):
    """Return functions mapping z=exp(i k_z dz) to zeta and branches of H."""
    nu = k0 * dz
    h = k0 * dx

    def zeta(z):
        z = np.asarray(z, complex)
        mu = (2.0 - z - 1.0 / z) / nu ** 2
        out = np.ones_like(z, dtype=complex)
        for a, b in pade:
            cL = b - 0.5j * h * a
            cR = b + 0.5j * h * a
            out = out * (1.0 - cR * mu) / (1.0 - cL * mu)
        return out

    # propagating branch: k_z = k0 sin(theta), theta in [0, 90)
    th = np.linspace(0.0, np.deg2rad(89.9), 20000)
    z = np.exp(1j * nu * np.sin(th))
    w = np.unwrap(np.angle(zeta(z)))[::-1]
    th = th[::-1]
    alpha_p = np.sin(k0 * np.sin(th) * dz) / dz

    # evanescent branch: k_z = i kappa
    kap = np.linspace(0.0, 100.0, 20000)
    z2 = np.exp(-kap * dz)
    w2 = np.unwrap(np.angle(zeta(z2)))
    alpha_e = 1j * np.sinh(kap * dz) / dz
    return {"w_prop": w, "alpha_prop": alpha_p,
            "w_evan": w2, "alpha_evan": alpha_e}


def exact_admittance(k0, dz, dx, omega, pade=PADE22):
    """Exact scalar DtN symbol H(omega) = i alpha(omega) on the beam band."""
    br = discrete_dispersion(k0, dz, dx, pade)
    o = np.asarray(omega, float)
    out = np.zeros(o.shape, complex)
    m = (o <= 0) & (o >= br["w_prop"][0])
    out[m] = 1j * np.interp(o[m], br["w_prop"], br["alpha_prop"].real)
    m2 = (o > 0) & (o <= br["w_evan"][-1])
    out[m2] = 1j * (1j * np.interp(o[m2], br["w_evan"], br["alpha_evan"].imag))
    return out


def build_kernel(k0, dz, dx, K=128, om_lo=-0.5, om_hi=0.05, ridge=0.1,
                 pade=PADE22, n_fit=1500):
    """Least-squares causal FIR fit to the exact discrete DtN symbol."""
    om = np.linspace(om_lo, om_hi, n_fit)
    H = exact_admittance(k0, dz, dx, om, pade)
    A = np.exp(-1j * np.outer(om, np.arange(K)))
    AtA = A.conj().T @ A
    Atb = A.conj().T @ H
    h = np.linalg.solve(AtA + ridge * np.eye(K), Atb)
    return h


def symbol_error(k0, dz, dx, h, om, pade=PADE22):
    """Max and RMS relative error of the fitted symbol on ``om``."""
    H = exact_admittance(k0, dz, dx, om, pade)
    A = np.exp(-1j * np.outer(om, np.arange(len(h))))
    Hf = A @ h
    err = np.abs(Hf - H)
    den = np.maximum(np.abs(H), 1e-12)
    return {"max_abs": float(err.max()),
            "rms_abs": float(np.sqrt(np.mean(err ** 2))),
            "max_rel": float(np.max(err / den)),
            "rms_rel": float(np.sqrt(np.mean((err / den) ** 2)))}


# --------------------------------------------------------------------------
class PE2DDtN:
    """2-D split-step Pade(2,2) marcher with the scalar convolution row."""

    def __init__(self, k0, dz, Nz, dx, h, pade=PADE22, Zs=0.0):
        self.k0 = float(k0)
        self.dz = float(dz)
        self.Nz = int(Nz)
        self.dx = float(dx)
        self.h = self.k0 * self.dx
        self.Dz = 1.0 / (self.k0 ** 2 * self.dz ** 2)
        self.Zs = complex(Zs)
        self.hcoef = np.asarray(h, dtype=complex).ravel()
        self.K = self.hcoef.size
        self.cL = [b - 0.5j * self.h * a for a, b in pade]
        self.cR = [b + 0.5j * self.h * a for a, b in pade]
        self._tmpl = [self._template(c) for c in self.cL]
        p = len(self.cL)
        self.hist_in = [[] for _ in range(p)]
        self.hist_out = [[] for _ in range(p)]

    def _template(self, cL):
        off = cL * self.Dz
        ab = np.zeros((3, self.Nz), dtype=complex)
        ab[0, 1:] = off
        ab[2, :-1] = off
        ab[1, :] = 1.0 - 2.0 * off
        return ab

    def _q_hist(self, hist):
        K = min(self.K - 1, len(hist))
        if K <= 0:
            return 0j
        # history is stored oldest -> newest; the k-th lag is hist[-k]
        return complex(np.dot(self.hcoef[1:K + 1],
                              np.asarray(hist[-K:][::-1], dtype=complex)))

    def step(self, u):
        z = u
        for j, (cL, cR) in enumerate(zip(self.cL, self.cR)):
            offL = cL * self.Dz
            offR = cR * self.Dz
            q_in = self.hcoef[0] * z[-1] + self._q_hist(self.hist_in[j])
            q_out_hist = self._q_hist(self.hist_out[j])
            alpha = -1j * self.hcoef[0]
            ab = self._tmpl[j].copy()
            ab[2, -2] = 2.0 * offL
            ab[1, -1] = 1.0 - 2.0 * offL + 2j * offL * self.dz * alpha
            rhs = np.empty(self.Nz, dtype=complex)
            rhs[1:-1] = (z[1:-1]
                         + offR * (z[2:] - 2.0 * z[1:-1] + z[:-2]))
            rhs[0] = 0.0
            rhs[-1] = (z[-1] + offR * (2.0 * z[-2] - 2.0 * z[-1])
                       + 2.0 * offR * self.dz * q_in
                       - 2.0 * offL * self.dz * q_out_hist)
            w = solve_banded((1, 1), ab, rhs)
            self.hist_in[j].append(z[-1])
            self.hist_out[j].append(w[-1])
            z = w
        return z

    def initial_field(self, z, z0, waist, theta_deg=0.0):
        kz = self.k0 * np.sin(np.deg2rad(theta_deg))
        u = (np.exp(-((z - z0) / waist) ** 2)
             * np.exp(1j * kz * z)).astype(complex)
        u[0] = 0.0
        return u

    def run(self, u0, nsteps, store=False):
        u = u0.copy()
        for _ in range(nsteps):
            u = self.step(u)
        return u
