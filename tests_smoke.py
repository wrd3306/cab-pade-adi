# -*- coding: utf-8 -*-
"""Smoke tests for the solver core.

1. refraction half step vs the analytic envelope phase
2. ghost-row reflection coefficient vs the analytic Robin law
3. agreement of the 2-D marcher with the spectral reference"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc

K0 = 2 * np.pi * 1e9 / 3e8


def test_halfstep():
    print("[1] refraction half step")
    dz, Nz, dx = 1.0, 400, 5.0
    z = np.arange(Nz) * dz
    n = 1.0003 * np.ones(Nz)
    n2 = n ** 2
    u0 = np.ones(Nz, dtype=complex)
    for both_full, label in ((True, "full phase (/2 twice)"), (False, "Strang (/4 twice)")):
        m = pc.PE2D(K0, dz, Nz, dx, n2=n2, both_full_refr=both_full)
        u = u0.copy()
        for _ in range(20):
            u = m.step(u)
        phase = np.angle(u[Nz // 2] / u0[Nz // 2])
        exact = K0 * (n[0] - 1.0) * 20 * dx
        print(f"    {label:22s} phase={phase:+.5f} rad  exact={exact:+.5f}  ratio={phase/exact:.3f}")
    return


def measure_R(theta_deg, dz=0.02, Zmax=200.0, dx=0.2, nsteps=400, kind="robin",
              upward=True):
    Nz = int(Zmax / dz)
    z = np.arange(Nz) * dz
    kz = K0 * np.sin(np.deg2rad(theta_deg))
    u0 = np.exp(1j * kz * z) if upward else np.exp(-1j * kz * z)
    bot = np.ones(Nz)
    nt = int(50 / dz)
    bot[:nt] = np.cos(np.pi * np.linspace(0, 1, nt) / 2) ** 2
    m = pc.PE2D(K0, dz, Nz, dx, top=kind)
    u = u0.copy()
    for _ in range(nsteps):
        u = m.step(u) * bot
    win = u[int((Zmax - 60) / dz):int((Zmax - 5) / dz)] * np.hanning(int(55 / dz))
    U = np.fft.fftshift(np.fft.fft(win))
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(win.size, d=dz))

    def amp(kk):
        j = int(np.argmin(np.abs(k - kk)))
        return float(np.sum(np.abs(U[max(0, j - 2):j + 3])))

    if upward:
        inc, ref = amp(kz), amp(-kz)
    else:
        inc, ref = amp(-kz), amp(kz)
    return ref / (inc + 1e-300)


def test_reflection():
    print("[2] ghost-row reflection, Robin alpha=k0")
    for th in (5, 10, 20, 30):
        r_up = measure_R(th, upward=True)
        r_dn = measure_R(th, upward=False)
        ana = pc.reflection_first_order(th, 1.0)
        print(f"    theta={th:2d}  R(up)={r_up:.4f}  R(down)={r_dn:.4f}  analytic={ana:.4f}")


def test_field():
    print("[3] 2-D field vs spectral reference (standard atmosphere, 50 km)")
    Nz, dz, dx, R = 800, 1.0, 10.0, 50e3
    z = np.arange(Nz) * dz
    prof = pc.standard_atmosphere(z)
    u0 = None
    m = pc.PE2D(K0, dz, Nz, dx, n2=prof ** 2)
    u0 = m.initial_field(z, 80.0, 15.0)
    peak0 = np.max(np.abs(u0))
    ss = pc.SSFT(K0, dz, Nz, dx, n2=prof ** 2, ntaper=100)
    u, _ = m.run(u0, int(R / dx), store=False)
    us, _ = ss.run(u0, int(R / dx))
    d1, d2 = pc.to_db(u, peak0), pc.to_db(us, peak0)
    mask = (z >= 5) & (z <= 700) & (d2 > -40)
    rms = float(np.sqrt(np.mean((d1[mask] - d2[mask]) ** 2)))
    print(f"    RMS interior = {rms:.3f} dB   peak_ratio={np.max(np.abs(u))/peak0:.4f}")


def test_cab_assembly():
    print("[4] CAB m-band assembly vs dense matrix")
    from scipy.linalg import solve_banded
    from pecore.cab import PE2DCAB, coeffs_from_roots
    from pecore.pade import PADE22
    dz, Nz, dx = 0.05, 50, 0.125
    c = coeffs_from_roots(np.full(4, 0.999), np.radians([6.0, 12.0, 20.0, 28.0]))
    cL = PADE22[1][0] - 0.5j * K0 * dx * PADE22[0][0]
    m = PE2DCAB(K0, dz, Nz, dx, c)
    mc = m._build(cL)
    off = cL * m.Dz
    A = np.zeros((Nz, Nz), dtype=complex)
    for i in range(1, Nz - 1):
        A[i, i] = 1 - 2 * off; A[i, i - 1] = off; A[i, i + 1] = off
    A[0, 0] = 1.0
    iN = Nz - 1
    A[iN, iN] = 1 - 2 * off - off * c[0]
    A[iN, iN - 1] = off - off * c[1]
    for j in range(3, 5):
        A[iN, iN - (j - 1)] = -off * c[j - 1]
    rng = np.random.default_rng(0)
    b = rng.standard_normal(Nz) + 1j * rng.standard_normal(Nz)
    err = np.max(np.abs(solve_banded((4, 1), mc, b) - np.linalg.solve(A, b)))
    print(f"    max |banded - dense| = {err:.2e}")
    assert err < 1e-11


def test_range_dependent():
    print("[5] range-dependent refractivity (n2x)")
    dz, Nz, dx = 0.25, 400, 10.0
    z = np.arange(Nz) * dz
    n2 = pc.evaporation_duct(z, 30.0, 50e-6) ** 2
    prof = pc.RangeProfile([0.0, 50e3], np.stack([n2, n2]))
    m_const = pc.PE2D(K0, dz, Nz, dx, n2=n2, top="robin")
    m_var = pc.PE2D(K0, dz, Nz, dx, n2x=prof, top="robin")
    u0 = m_const.initial_field(z, 10.0, 8.0)
    a, _ = m_const.run(u0, 20, store=False)
    b, _ = m_var.run(u0, 20, store=False)
    err = float(np.max(np.abs(a - b)))
    print(f"    constant RangeProfile vs n2=: max diff = {err:.2e}")
    assert err < 1e-12

    prof2 = pc.range_dependent_duct(z, [0.0, 25e3, 50e3],
                                    [50e-6, 30e-6, 50e-6], 30.0)
    n2_weak = pc.evaporation_duct(z, 30.0, 30e-6) ** 2
    assert np.allclose(prof2.n2(0.0), n2)
    assert np.allclose(prof2.n2(25e3), n2_weak)
    assert np.allclose(prof2.n2(12.5e3), 0.5 * (n2 + n2_weak))

    # range dependence must change the field when the duct strength changes
    prof3 = pc.range_dependent_duct(z, [0.0, 25e3, 50e3],
                                    [50e-6, 30e-6, 50e-6], 30.0)
    m3 = pc.PE2D(K0, dz, Nz, dx, n2x=prof3, top="robin")
    c, _ = m3.run(u0, 200, store=False)
    print(f"    varying-duct field change over 2 km = "
          f"{np.max(np.abs(c - a)):.2e}")


if __name__ == "__main__":
    test_halfstep()
    test_reflection()
    test_field()
    test_cab_assembly()
    test_range_dependent()
