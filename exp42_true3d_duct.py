# -*- coding: utf-8 -*-
"""exp42 -- a genuinely three-dimensional case: a finite-width evaporation duct.

The 3-D validation of exp14 used a separable Gaussian initial field in a
y-invariant medium; the y and z factors evolve independently, so the measured
reflection equals the 2-D one.  This experiment removes that degeneracy in the
medium itself: the 30 m, 50 M-unit duct is present only for |y| <= 30 m and is
tapered to zero by |y| = 70 m, while a finite y-aperture antenna (waist 20 m)
sits at y = 0, z = 10 m.  The field that reaches the top is therefore
y-dependent and the 3-D result differs from the 2-D (y-invariant) control.

Reference: a three-dimensional odd-extended split-step Fourier march on a tall
domain (300 m, taper above 290 m), with the same y-varying n^2(y,z).  The
physical top is 100 m; the reference has no boundary at 100 m and its taper is
10 m above 290 m, so the measurement window (0-100 m) is free of the taper
reflection.

Output: data/exp42_true3d_duct.json,
        figures/exp42_true3d_duct.png.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.cab3d import PE3DCAB
from pecore.cap3d import PE3DStretched

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(DAT, "exp42_true3d_duct.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
ZREF = 300.0
NZR = int(round(ZREF / DZ))
NY, DY = 48, 5.0
DX = 10.0
RMAX = 5000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ = 10.0, 20.0, 8.0
DUCT_H, DUCT_STRENGTH = 30.0, 50e-6
YW0, YW1 = 30.0, 70.0

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
C4 = np.array([complex(a, b) for a, b in
               zip(next(r for r in DES if r["m"] == 4)["c_re"],
                   next(r for r in DES if r["m"] == 4)["c_im"])])

Y = (np.arange(NY) - NY // 2) * DY
Z = np.arange(NZ) * DZ
ZR = np.arange(NZR) * DZ


def strength(y):
    """Duct strength (M-units -> refractive-index deficit) versus y."""
    a = np.abs(np.asarray(y, dtype=float))
    s = np.where(a <= YW0, 1.0, 0.0)
    m = (a > YW0) & (a < YW1)
    s[m] = 0.5 * (1.0 + np.cos(np.pi * (a[m] - YW0) / (YW1 - YW0)))
    return DUCT_STRENGTH * s


def n2_yz(z, y):
    """n^2(y,z) on the (Ny, Nz) grid; 30 m, 50 M-unit duct of finite width."""
    out = np.empty((y.size, z.size))
    for iy, yy in enumerate(y):
        out[iy, :] = pc.evaporation_duct(z, DUCT_H, strength(yy)) ** 2
    return out


def launch(nz):
    z = np.arange(nz) * DZ
    Yg, Zg = np.meshgrid(Y, z, indexing="ij")
    u = (np.exp(-(Yg / WY) ** 2 - ((Zg - Z_ANT) / WZ) ** 2)).astype(complex)
    u[:, 0] = 0.0
    return u


def eff_rank(a):
    s = np.linalg.svd(a, compute_uv=False)
    return float((s ** 2).sum() ** 2 / (s ** 4).sum())


def draw_figure(out):
    """Fig. 4/5: (a) y-averaged loss against height; (b) loss at z=10 m vs y."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ref_loss = np.asarray(out["profiles"]["reference"]["loss_z"])
    cab_loss = np.asarray(out["profiles"]["cab"]["loss_z"])
    ghost_loss = np.asarray(out["profiles"]["ghost"]["loss_z"])
    a1.plot(Z, ref_loss, "k-", lw=1.4, label="3-D SSFT reference")
    a1.plot(Z, cab_loss, "C0-", lw=1.1, label="CAB $m=4$")
    a1.plot(Z, ghost_loss, "C3--", lw=1.1, label="ghost")
    a1.set_xlabel("height $z$ (m)", fontsize=9.5)
    a1.set_ylabel("y-averaged loss (dB)", fontsize=9.5)
    a1.set_xlim(0, 100)
    a1.set_ylim(-80, 5)
    a1.tick_params(labelsize=8.6)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=7.0, loc="upper right", framealpha=0.95,
              borderpad=0.35, handlelength=1.6, labelspacing=0.25)
    a1.set_title("(a) loss at 5 km, finite-width duct", fontsize=9.0)
    a2.plot(Y, out["profiles"]["reference"]["loss_y_at_10m"], "k-", lw=1.4,
            label="3-D SSFT reference")
    a2.plot(Y, out["profiles"]["cab"]["loss_y_at_10m"], "C0-", lw=1.1,
            label="CAB $m=4$")
    a2.plot(Y, out["profiles"]["ghost"]["loss_y_at_10m"], "C3--", lw=1.1,
            label="ghost")
    a2.axvspan(-YW1, -YW0, color="0.9")
    a2.axvspan(YW0, YW1, color="0.9")
    a2.set_xlabel("cross-range $y$ (m)", fontsize=9.5)
    a2.set_ylabel("loss at $z=10$ m (dB)", fontsize=9.5)
    a2.set_xlim(-90, 90)
    a2.set_ylim(-80, 5)
    a2.tick_params(labelsize=8.6)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=7.0, loc="lower center", framealpha=0.95,
              borderpad=0.35, handlelength=1.6, labelspacing=0.25)
    a2.set_title("(b) cross-range structure of the 3-D field", fontsize=9.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "exp42_true3d_duct.png"), dpi=200,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp42_true3d_duct.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    t00 = time.time()
    out = {"config": {
        "f_Hz": 1e9, "k0": K0, "dz": DZ, "Zmax_m": ZMAX, "Nz": NZ,
        "Ny": NY, "dy": DY, "dx": DX, "range_m": RMAX, "nsteps": NSTEP,
        "z_antenna_m": Z_ANT, "waist_y_m": WY, "waist_z_m": WZ,
        "duct_height_m": DUCT_H, "duct_strength_M_units": DUCT_STRENGTH * 1e6,
        "duct_y_full_m": YW0, "duct_y_zero_m": YW1,
        "reference": "3-D odd-extended SSFT, Zmax=300 m, taper in 290-300 m",
        "cab_m": 4, "cap_atten_neper": 12.0},
        "metrics": {}, "profiles": {}, "wall_s": {}}

    n2m = n2_yz(Z, Y)
    n2r = n2_yz(ZR, Y)
    u0m = launch(NZ)
    u0r = launch(NZR)
    p0 = float(np.sum(np.abs(u0m) ** 2))
    peak = float(np.max(np.abs(u0m)))

    # ---- 3-D SSFT reference on the tall domain ---------------------------
    print("== 3-D odd-extended SSFT reference (300 m) ==", flush=True)
    t0 = time.time()
    ref = pc.SSFTDirichlet(K0, DZ, NZR, DX, n2=n2r, ntaper=200, Ny=NY,
                           dy=DY)
    uref, _ = ref.run(u0r, NSTEP)
    wall_ref = time.time() - t0
    out["wall_s"]["reference"] = wall_ref
    dref = pc.to_db(uref, peak)
    core = (ZR <= 40.0) & (dref > -40.0)
    full = (ZR <= 100.0) & (dref > -40.0)
    out["reference"] = {
        "power_ratio": float(np.sum(np.abs(uref) ** 2) / p0),
        "n_core_points": int(core.sum()), "n_full_points": int(full.sum()),
        "wall_s": wall_ref,
        "eff_rank_final": eff_rank(uref[:, :NZ]),
        "top_amp_vs_y": [float(v) for v in
                         np.max(np.abs(uref[:, 700:]), axis=1)]}
    print(f"  reference power {out['reference']['power_ratio']:.4f}, "
          f"core {core.sum()}, full {full.sum()}, wall {wall_ref:.0f}s, "
          f"eff_rank {out['reference']['eff_rank_final']:.2f}", flush=True)
    # a 2-D reference (y-invariant duct, same centre profile) on the same grid
    n2_2d = pc.evaporation_duct(Z, DUCT_H, DUCT_STRENGTH) ** 2
    n2r_2d = pc.evaporation_duct(ZR, DUCT_H, DUCT_STRENGTH) ** 2
    ref2 = pc.SSFTDirichlet(K0, DZ, NZR, DX, n2=n2r_2d, ntaper=200)
    u0_2d = (np.exp(-((ZR - Z_ANT) / WZ) ** 2)).astype(complex)
    u0_2d[0] = 0.0
    p0_2d = float(np.sum(np.abs(u0_2d) ** 2))
    uref2, _ = ref2.run(u0_2d, NSTEP)
    dref2 = pc.to_db(uref2, peak)

    # ---- 3-D marchers ----------------------------------------------------
    def run3d(boundary, ncap=0):
        u = u0m.copy()
        if boundary == "ghost":
            m = pc.PE3D(K0, DY, NY, DZ, NZ, DX, n2=n2m, top="robin", alpha0=K0)
        elif boundary == "cab":
            m = PE3DCAB(K0, DY, NY, DZ, NZ, DX, C4, n2=n2m)
        elif boundary == "cap":
            m = PE3DStretched(K0, DY, NY, DZ, NZ, DX, ncap=ncap, n2=n2m,
                              atten_neper=12.0)
            u = np.concatenate([u, np.zeros((NY, ncap), dtype=complex)], axis=1)
        else:
            raise ValueError(boundary)
        t0 = time.time()
        for _ in range(NSTEP):
            u = m.step(u)
        wall = time.time() - t0
        up = u[:, :ncap + NZ][:, :NZ] if ncap else u
        return up, wall

    def score(up, tag, wall):
        d = pc.to_db(up, peak)
        core_m = (Z <= 40.0) & (dref[:, :NZ] > -40.0)
        full_m = (Z <= 100.0) & (dref[:, :NZ] > -40.0)
        # pointwise (y,z) and y-averaged profile metrics
        rms_core = float(np.sqrt(np.mean(
            (d[core_m] - dref[:, :NZ][core_m]) ** 2)))
        rms_full = float(np.sqrt(np.mean(
            (d[full_m] - dref[:, :NZ][full_m]) ** 2)))
        da = 10 * np.log10(np.mean(np.abs(up) ** 2, axis=0) + 1e-300)
        dr = 10 * np.log10(np.mean(np.abs(uref[:, :NZ]) ** 2, axis=0) + 1e-300)
        core1 = (Z <= 40.0) & (dr > -40.0)
        rms_core_yavg = float(np.sqrt(np.mean((da[core1] - dr[core1]) ** 2)))
        rec = {"boundary": tag, "wall_s": wall,
               "rms_core_dB": rms_core, "rms_full_dB": rms_full,
               "rms_core_yavg_dB": rms_core_yavg,
               "power_ratio": float(np.sum(np.abs(up) ** 2) / p0),
               "max_amp_final": float(np.max(np.abs(up))),
               "max_amp_run": float(np.max(np.abs(up))),
               "eff_rank_final": eff_rank(up),
               "top_amp_vs_y": [float(v) for v in np.max(np.abs(up[:, 700:]), axis=1)]}
        print(f"  {tag:6s}: core {rms_core:.3f} dB (y-avg {rms_core_yavg:.3f}), "
              f"full {rms_full:.3f} dB, power {rec['power_ratio']:.4f}, "
              f"eff_rank {rec['eff_rank_final']:.2f} ({wall:.0f}s)", flush=True)
        return rec

    for tag, boundary, ncap in (("ghost", "ghost", 0),
                                ("cab", "cab", 0),
                                ("cap20", "cap", 20),
                                ("cap80", "cap", 80)):
        up, wall = run3d(boundary, ncap)
        out["metrics"][tag] = score(up, tag, wall)
        out["profiles"][tag] = {
            "loss_z": (10 * np.log10(np.mean(np.abs(up) ** 2, axis=0)
                                     + 1e-300)).tolist(),
            "loss_y_at_10m": (10 * np.log10(np.abs(up[:, 200]) ** 2
                                           + 1e-300)).tolist()}
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)
    out["profiles"]["reference"] = {
        "loss_z": (10 * np.log10(np.mean(np.abs(uref[:, :NZ]) ** 2, axis=0)
                                 + 1e-300)).tolist(),
        "loss_y_at_10m": (10 * np.log10(np.abs(uref[:, 200]) ** 2
                                       + 1e-300)).tolist()}

    # ---- 2-D control (y-invariant duct) ----------------------------------
    print("== 2-D y-invariant control ==", flush=True)
    u0_2 = (np.exp(-((Z - Z_ANT) / WZ) ** 2)).astype(complex)
    u0_2[0] = 0.0
    p02 = float(np.sum(np.abs(u0_2) ** 2))

    def run2d(boundary, ncap=0):
        u = u0_2.copy()
        if boundary == "ghost":
            m = pc.PE2D(K0, DZ, NZ, DX, n2=n2_2d, top="robin", alpha0=K0)
        elif boundary == "cab":
            m = PE2DCAB(K0, DZ, NZ, DX, C4, n2=n2_2d)
        else:
            m = pc.PE2DStretched(K0, DZ, NZ, DX, ncap=ncap, n2=n2_2d,
                                 atten_neper=12.0)
            u = np.concatenate([u, np.zeros(ncap, dtype=complex)])
        t0 = time.time()
        for _ in range(NSTEP):
            u = m.step(u)
        return u[:NZ], time.time() - t0

    ctrl = {}
    for tag, boundary, ncap in (("ghost", "ghost", 0), ("cab", "cab", 0),
                                ("cap20", "cap", 20), ("cap80", "cap", 80)):
        up, wall = run2d(boundary, ncap)
        d = pc.to_db(up, peak)
        core2 = (Z <= 40.0) & (dref2[:NZ] > -40.0)
        full2 = (Z <= 100.0) & (dref2[:NZ] > -40.0)
        d2 = dref2[:NZ]
        rec = {"rms_core_dB": float(np.sqrt(np.mean(
                   (d[core2] - d2[core2]) ** 2))),
               "rms_full_dB": float(np.sqrt(np.mean(
                   (d[full2] - d2[full2]) ** 2))),
               "power_ratio": float(np.sum(np.abs(up) ** 2) / p02),
               "wall_s": wall}
        ctrl[tag] = rec
        print(f"  2-D {tag:6s}: core {rec['rms_core_dB']:.3f} dB, "
              f"full {rec['rms_full_dB']:.3f} dB ({wall:.1f}s)", flush=True)
    out["control_2d"] = ctrl

    # ---- figure ---------------------------------------------------------
    draw_figure(out)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT} and exp42_true3d_duct.png in {time.time()-t00:.0f}s",
          flush=True)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        out = json.load(open(OUT))
        draw_figure(out)
        print("replotted", OUT)
    else:
        main()
