# -*- coding: utf-8 -*-
r"""Sub-cell (cut-cell) Dirichlet terrain for the vertical ADI sweep.

The flat lower boundary of the marchers is the PEC row ``psi_0 = 0``.  Terrain
is imposed inside the vertical sweep as a Dirichlet surface at height
``h(x, y)``.  Two discretisations of that surface are provided:

``staircase`` (surface snapped to the nearest grid row)
    The surface is snapped to the nearest grid row,
    row ``i`` is replaced by the identity (``psi_i = 0``) and the field below
    it is masked.

``cutcell`` (sub-cell)
    The surface is kept at its exact fractional position.  Write
    ``h/dz = i + theta`` with ``i = floor(h/dz)`` and ``0 <= theta < 1``, so the
    surface lies a distance ``(1-theta) dz`` below row ``i+1``.  Using the
    pressure-release value ``psi(h) = 0``, the second divided difference at the
    first interior row ``i+1`` is

        psi''(z_{i+1}) ~ 2 [ psi_{i+2}/(2-theta) - psi_{i+1}/(1-theta) ] / dz^2 ,

    i.e. the standard non-uniform (Shortley--Weller) cut-cell stencil.  It is
    obtained by eliminating the below-surface value with the linear condition
    at the surface and it is exact for quadratic fields, so the local
    truncation error is second order in the interior and the scheme converges
    at second order in ``dz`` (see ``exp19``).  Rows below the surface are
    decoupled and masked as in the staircase case.  ``theta = 0`` reduces
    bit-for-bit to the staircase row (the caller dispatches on ``theta == 0``).

``cutcell_weights`` returns the two stencil weights ``(diag, up)`` in units of
``1/dz^2``.  The explicit (right-hand-side) operator uses the *same* stencil
with ``c_R`` in place of ``c_L``.
"""

from __future__ import annotations

import numpy as np

#: Fractions closer than this to a grid row are snapped onto it.  A surface
#: exactly on a row then takes the staircase path, which is bit-identical to
#: the staircase implementation.
SNAP = 1e-10


def split_height(h, dz, i_max):
    """Return ``(i, theta)`` for one surface height.

    ``i = floor(h/dz)`` (clipped to ``i_max``) and ``theta`` in ``[0, 1)``.
    ``theta == 0`` means the surface lies on row ``i``.
    """
    if h <= 0.0:
        return 0, 0.0
    q = float(h) / float(dz)
    i = int(np.floor(q))
    theta = q - i
    if theta > 1.0 - SNAP:
        i += 1
        theta = 0.0
    elif theta < SNAP:
        i = int(np.floor(q + SNAP))
        theta = 0.0
    if i > i_max:
        return int(i_max), 0.0
    return i, theta


def cutcell_weights(theta):
    """Weights ``(diag, up)`` of ``psi''`` at the first row above the surface.

    ``psi'' ~ (diag * psi_{i+1} + up * psi_{i+2}) / dz^2`` with the surface
    value ``psi(h) = 0`` eliminated.
    """
    theta = float(theta)
    return -2.0 / (1.0 - theta), 2.0 / (2.0 - theta)


def surface_cells(h_arr, dz, i_max):
    """Vectorised :func:`split_height` over a cross-range height array."""
    a = np.atleast_1d(np.asarray(h_arr, dtype=float)).ravel()
    out = [split_height(v, dz, i_max) for v in a]
    i = np.array([c[0] for c in out], dtype=int)
    theta = np.array([c[1] for c in out], dtype=float)
    return i, theta
