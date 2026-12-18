# -*- coding: utf-8 -*-
"""Error metrics shared by all experiments.

Two error metrics are kept strictly separate and are always reported together
for the same run:

* ``rms_mainlobe_db``  -- RMS difference of the propagation-loss curves (dB)
  inside a main-lobe window that is defined *before* the comparison and
  excludes points more than ``floor_db`` below the reference peak.
* ``peak_angle_deg``   -- elevation angle of the beam maximum, obtained from
  the vertical wavenumber spectrum of the field at the final range.

Both are computed against the same split-step Fourier reference and with the
same window for every propagator.
"""

from __future__ import annotations

import numpy as np


def to_db(a, ref=None):
    a = np.abs(a)
    ref = a.max() if ref is None else ref
    return 20.0 * np.log10(a / ref + 1e-30)


def rms_mainlobe_db(db_a, db_b, z=None, z_peak=None, half_width=None,
                    floor_db=-30.0):
    """RMS dB difference inside a main-lobe window.

    The window is ``|z - z_peak| <= half_width`` intersected with the points
    where the reference is above ``floor_db`` relative to its peak.
    """
    db_a = np.asarray(db_a); db_b = np.asarray(db_b)
    if z is None:
        z = np.arange(db_a.size, dtype=float)
    if z_peak is None:
        z_peak = z[int(np.argmax(db_b))]
    if half_width is None:
        half_width = 0.25 * (z[-1] - z[0])
    m = (np.abs(z - z_peak) <= half_width) & (db_b > floor_db)
    if not np.any(m):
        return float("nan"), int(0)
    return float(np.sqrt(np.mean((db_a[m] - db_b[m]) ** 2))), int(m.sum())


def peak_angle_deg(u, z, k0, window="hann", kz_min=0.0):
    """Elevation angle of the strongest component of a vertical slice."""
    u = np.asarray(u)
    n = u.size
    if window == "hann":
        w = np.hanning(n)
    else:
        w = np.ones(n)
    spec = np.abs(np.fft.fftshift(np.fft.fft(u * w)))
    kz = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=z[1] - z[0]))
    m = (kz > kz_min) & (kz < k0)
    if not np.any(m):
        return float("nan")
    kz_peak = kz[m][int(np.argmax(spec[m]))]
    return float(np.rad2deg(np.arcsin(np.clip(kz_peak / k0, -1.0, 1.0))))


def centroid_angle_deg(u, z, x, z0):
    """Beam-axis angle from the intensity centroid of a vertical slice."""
    p = np.abs(u) ** 2
    zc = float(np.sum(z * p) / (np.sum(p) + 1e-300))
    return float(np.rad2deg(np.arctan2(zc - z0, x)))


def reflection_from_standings(u, dz, k0, kz, z_lo, z_hi):
    """Reflection coefficient of a stationary plane wave seen by a boundary row.

    ``u`` contains an incident ``exp(i kz z)`` and a reflected ``exp(-i kz z)``
    component.  FFT a window ``[z_lo, z_hi]`` and return
    ``|A(-kz)| / |A(+kz)|``.
    """
    i0, i1 = int(z_lo / dz), int(z_hi / dz)
    win = u[i0:i1] * np.hanning(i1 - i0)
    U = np.fft.fftshift(np.fft.fft(win))
    k = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(win.size, d=dz))

    def amp(kk):
        j = int(np.argmin(np.abs(k - kk)))
        sl = slice(max(0, j - 2), min(k.size, j + 3))
        return float(np.sum(np.abs(U[sl])))

    inc = amp(kz)
    ref = amp(-kz)
    return ref / (inc + 1e-300)
