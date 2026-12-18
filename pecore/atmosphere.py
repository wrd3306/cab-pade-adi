# -*- coding: utf-8 -*-
"""Atmospheric refractivity profiles used by the experiments."""

from __future__ import annotations

import numpy as np


def free_space(z):
    return np.ones_like(np.asarray(z, dtype=float))


def standard_atmosphere(z):
    r"""``n(z) = 1 + 300e-6 exp(-z/7000)``."""
    z = np.asarray(z, dtype=float)
    return 1.0 + 300e-6 * np.exp(-z / 7000.0)


def evaporation_duct(z, duct_height=40.0, duct_strength=50e-6):
    r"""Standard atmosphere plus a Paulus--Jeske surface duct.

    ``Delta n(z) = delta_max (z/h_d) exp(1 - z/h_d)`` for ``z < h_d``.
    """
    z = np.asarray(z, dtype=float)
    n = standard_atmosphere(z)
    mask = z < duct_height
    delta = np.zeros_like(z)
    delta[mask] = (duct_strength * (z[mask] / duct_height)
                   * np.exp(1.0 - z[mask] / duct_height))
    return n + delta


def get_profile(name, z, **kwargs):
    if name == "free":
        return free_space(z)
    if name == "standard":
        return standard_atmosphere(z)
    if name == "duct":
        return evaporation_duct(z, **kwargs)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Range-dependent (x, z) refractivity
# --------------------------------------------------------------------------
class RangeProfile:
    r"""Range-dependent refractive index built from profiles at range stations.

    A refraction profile that varies with range is read either from a table
    of profiles at ``K`` range stations (this class) or from a callable
    ``x -> n2(z)``; the marchers accept either through their ``n2x``
    parameter.  The table is interpolated linearly in range, which places the
    range dependence on the same second-order footing as the split-step
    refraction half step of :mod:`pecore.pade`.

    Parameters
    ----------
    x_nodes : (K,) increasing range stations (m)
    n2_nodes : (K, Nz) or (Nz,) refractive index squared at each station
    """

    def __init__(self, x_nodes, n2_nodes):
        x = np.asarray(x_nodes, dtype=float).ravel()
        n2 = np.asarray(n2_nodes, dtype=float)
        if n2.ndim == 1:
            n2 = n2[None, :]
        if x.size < 2:
            raise ValueError("need at least two range stations")
        if not np.all(np.diff(x) > 0.0):
            raise ValueError("x_nodes must be strictly increasing")
        if n2.shape[0] != x.size:
            raise ValueError("n2_nodes must have one row per range station")
        self.x_nodes = x
        self.n2_nodes = n2
        self.Nz = n2.shape[1]

    def n2(self, x):
        """Refractive index squared at range ``x`` (linear in range)."""
        x = float(x)
        if x <= self.x_nodes[0]:
            return self.n2_nodes[0].copy()
        if x >= self.x_nodes[-1]:
            return self.n2_nodes[-1].copy()
        i = int(np.searchsorted(self.x_nodes, x, side="right") - 1)
        t = (x - self.x_nodes[i]) / (self.x_nodes[i + 1] - self.x_nodes[i])
        return (1.0 - t) * self.n2_nodes[i] + t * self.n2_nodes[i + 1]

    def __call__(self, x):
        return self.n2(x)


def range_dependent_duct(z, x_nodes, strengths, duct_height=30.0):
    r"""Evaporation duct whose strength varies with range.

    Returns a :class:`RangeProfile` holding ``n^2`` from
    :func:`evaporation_duct` with a different duct deficit at every range
    station: ``strengths`` is a sequence of ``K`` deficits (e.g. 50e-6).  The
    standard-atmosphere background is kept.
    """
    z = np.asarray(z, dtype=float)
    x_nodes = np.asarray(x_nodes, dtype=float).ravel()
    strengths = np.asarray(strengths, dtype=float).ravel()
    if strengths.size != x_nodes.size:
        raise ValueError("one duct strength per range station")
    nodes = np.stack([evaporation_duct(z, duct_height, s) ** 2
                      for s in strengths])
    return RangeProfile(x_nodes, nodes)


def profile_n2(profile, x, Nz=None):
    """Evaluate a range-dependent profile at range ``x``.

    ``profile`` may be a :class:`RangeProfile`, any object with an ``n2``
    method, or a callable ``x -> n2``.  The result is returned as a
    one-dimensional array; it is resized to ``Nz`` when that is given.
    """
    if profile is None:
        raise ValueError("profile is None")
    if hasattr(profile, "n2"):
        n2 = profile.n2(x)
    elif callable(profile):
        n2 = profile(x)
    else:
        raise TypeError("profile must be a RangeProfile or a callable x -> n2")
    n2 = np.asarray(n2, dtype=float)
    if Nz is not None and n2.shape != (Nz,):
        n2 = np.resize(n2, Nz)
    return n2
