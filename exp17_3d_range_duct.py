# -*- coding: utf-8 -*-
"""exp17 -- three-dimensional range-dependent duct: is the CAB only for a
homogeneous half-space?

The compressor of exp14 is a homogeneous free-space half-space; here the
3-D ADI march itself carries a refractive index that varies with range,
n(x, z), read through the ``n2x`` parameter of the marchers
(:class:`pecore.atmosphere.RangeProfile`).  A 30 m evaporation duct at
1 GHz whose strength runs 50 -> 30 -> 50 ppm over 50 km is compared with a
constant 50 ppm control, and three upper boundaries are run on the same
fields:

  * the ghost row (alpha = k0) of PE3D,
  * the compact absorbing boundary (CAB) m = 4 designed for this grid
    (dz = 0.25 m, cab_grid_scaling.json),
  * the odd-extended split-step Fourier reference (SSFTDirichlet, Ny > 1).

Grid: Ny = 32, dy = 20 m, dz = 0.25 m (alpha dz = 5.24, so the ghost row is
pole-free but reactive), Zmax = 100 m, dx = 10 m, 50 km.

Reported: core RMS difference from the reference, power budget, long-run
stability (maximum amplitude versus range), wall time.  All numbers quoted
in Section VI-G are fields of ``data/exp17_3d_range_duct.json``.
"""
import os
import sys
import json
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab3d import PE3DCAB

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp17_3d_range_duct.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.25
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
NY, DY = 32, 20.0
DX = 10.0
RMAX = 50e3
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ = 10.0, 30.0, 8.0
DUCT_HEIGHT = 30.0
STRONG, WEAK = 50e-6, 30e-6
REC = 250

Z = np.arange(NZ) * DZ
X_NODES = np.linspace(0.0, RMAX, 11)
# 50 ppm at both ends, 30 ppm at mid-range (cos^2 transition)
STRENGTHS = WEAK + (STRONG - WEAK) * np.cos(np.pi * X_NODES / RMAX) ** 2

profiles = {
    "varying": pc.range_dependent_duct(Z, X_NODES, STRENGTHS, DUCT_HEIGHT),
    "constant": pc.RangeProfile([0.0, RMAX],
                                np.stack([pc.evaporation_duct(
                                    Z, DUCT_HEIGHT, STRONG) ** 2] * 2)),
}

DES = {(r["m"], round(r["dz"], 6)): r for r in
       json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]}
CAB4 = np.array([complex(a, b) for a, b in
                 zip(DES[(4, DZ)]["c_re"], DES[(4, DZ)]["c_im"])])

out = {
    "config": {"f_Hz": 1e9, "dz": DZ, "Zmax": ZMAX, "Nz": NZ, "Ny": NY,
               "dy": DY, "dx": DX, "range_m": RMAX, "nsteps": NSTEP,
               "z_antenna_m": Z_ANT, "waist_y_m": WY, "waist_z_m": WZ,
               "duct_height_m": DUCT_HEIGHT, "strength_ppm_end": 50,
               "strength_ppm_mid": 30, "alpha_dz": K0 * DZ,
               "x_nodes_m": X_NODES.tolist(),
               "strength_profiles_ppm": (STRENGTHS * 1e6).tolist(),
               "cab_m": 4, "cab_maxR_dB": float(DES[(4, DZ)]["maxR_dB"]),
               "cab_R_at_deg": DES[(4, DZ)]["R_at_deg"]},
    "ghost_reflection": {},
    "environments": {},
}


def dump():
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


# exact discrete reflection of the ghost row on this grid, for the text
alpha = K0
th = np.linspace(5.0, 30.0, 2001)
kd = K0 * np.sin(np.deg2rad(th)) * DZ
Rg = np.abs(np.sin(kd) - alpha * DZ) / np.abs(np.sin(kd) + alpha * DZ)
out["ghost_reflection"] = {
    "alpha_dz": float(alpha * DZ),
    "maxR": float(Rg.max()), "minR": float(Rg.min()),
    "R_at_deg": {f"{t:g}": float(np.abs(np.sin(K0 * np.sin(np.deg2rad(t)) * DZ)
                                       - alpha * DZ)
                                / np.abs(np.sin(K0 * np.sin(np.deg2rad(t)) * DZ)
                                         + alpha * DZ))
                 for t in (5.0, 15.0, 30.0)},
}
print(f"ghost row on dz={DZ}: alpha dz={alpha*DZ:.2f}, "
      f"R={out['ghost_reflection']['minR']:.3f}...{Rg.max():.3f}", flush=True)


def run_case(name, profile):
    env = {}
    runs = {}
    launch = pc.PE3D(K0, DY, NY, DZ, NZ, DX, top="robin")
    u0 = launch.initial_field(Z_ANT, WY, WZ)
    p0 = float(np.sum(np.abs(u0) ** 2))
    for boundary in ("ghost", "cab", "reference"):
        t0 = time.time()
        if boundary == "ghost":
            m = pc.PE3D(K0, DY, NY, DZ, NZ, DX, top="robin", n2x=profile)
            u = u0.copy()
            steep = lambda uu: m.step(uu)
        elif boundary == "cab":
            m = PE3DCAB(K0, DY, NY, DZ, NZ, DX, CAB4, n2x=profile)
            u = u0.copy()
            steep = lambda uu: m.step(uu)
        else:
            m = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2x=profile, ntaper=80,
                                 Ny=NY, dy=DY)
            u = m.extend(u0)
            steep = lambda uu: m.step(uu)
        hist = [float(np.max(np.abs(u)))]
        for k in range(NSTEP):
            u = steep(u)
            if (k + 1) % REC == 0:
                if boundary == "reference":
                    hist.append(float(np.max(np.abs(u[:, NZ:2 * NZ]))))
                else:
                    hist.append(float(np.max(np.abs(u))))
        wall = time.time() - t0
        uf = u[:, NZ:2 * NZ] if boundary == "reference" else u
        p1 = float(np.sum(np.abs(uf) ** 2) / p0)
        power_z = np.mean(np.abs(uf) ** 2, axis=0)
        runs[boundary] = {
            "hist": hist, "hist_every": REC, "wall_s": wall,
            "power_ratio": p1, "max_amp": float(np.max(np.abs(uf))),
            "max_over_run": float(np.max(hist)),
            "power_z": power_z.tolist(),
            "stable": bool(np.isfinite(hist[-1]) and hist[-1] < 1e3),
        }
        print(f"  {name:8s} {boundary:9s}: power={p1:.4f} "
              f"max|u|={np.max(np.abs(uf)):.3e} run_max={np.max(hist):.3e} "
              f"({wall:.0f}s)", flush=True)
        dump()
    # metrics against the odd-extended reference
    pref = np.asarray(runs["reference"]["power_z"])
    db_ref = 10 * np.log10(pref / pref.max() + 1e-30)
    core = (Z <= 40.0) & (db_ref > -40.0)
    wide = (Z <= 100.0) & (db_ref > -40.0)
    for boundary in runs:
        p = np.asarray(runs[boundary]["power_z"])
        db = 10 * np.log10(p / pref.max() + 1e-30)
        runs[boundary]["rms_core_dB"] = float(np.sqrt(np.mean(
            (db[core] - db_ref[core]) ** 2)))
        runs[boundary]["rms_0_100_dB"] = float(np.sqrt(np.mean(
            (db[wide] - db_ref[wide]) ** 2)))
        runs[boundary]["mean_offset_core_dB"] = float(np.mean(
            db[core] - db_ref[core]))
        runs[boundary]["db_z"] = db.tolist()
    runs["reference"]["rms_core_dB"] = 0.0
    runs["reference"]["rms_0_100_dB"] = 0.0
    runs["reference"]["mean_offset_core_dB"] = 0.0
    runs["reference"]["db_z"] = db_ref.tolist()
    runs["core_mask"] = {"z_max_m": 40.0, "ref_floor_dB": -40.0,
                         "n_points": int(core.sum())}
    env["runs"] = runs
    return env


for name, profile in profiles.items():
    print(f"environment: {name}", flush=True)
    out["environments"][name] = run_case(name, profile)
    dump()

# ---------------------------------------------------------------- figure
vary = out["environments"]["varying"]["runs"]
const = out["environments"]["constant"]["runs"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7))
for key, style, lab in (
        ("reference", "k-", "odd-extended SSFT"),
        ("cab", "C2-", "CAB $m=4$"),
        ("ghost", "C0--", "ghost row ($\\alpha=k_0$)")):
    ax1.plot(Z, vary[key]["db_z"], style, lw=1.3, label=lab)
ax1.set_xlim(0, 100)
ax1.set_ylim(-45, 1)
ax1.set_xlabel("Height $z$ (m)")
ax1.set_ylabel("loss (dB, rel. reference peak)")
ax1.set_title("(a) range-varying duct at 50 km")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=7)

rr = np.arange(len(vary["cab"]["hist"])) * REC * DX
for key, style, lab in (("cab", "C2-", "CAB $m=4$"),
                        ("ghost", "C0--", "ghost row")):
    ax2.semilogy(rr, vary[key]["hist"], style, lw=1.2, label=lab)
ax2.set_xlabel("Range (m)")
ax2.set_ylabel("max $|u|$")
ax2.set_title("(b) 3-D stability, range-varying duct")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "exp17_3d_range_duct.png"), dpi=180,
            bbox_inches="tight", facecolor="white")

for name in profiles:
    r = out["environments"][name]["runs"]
    print(f"{name:8s}: core RMS ghost={r['ghost']['rms_core_dB']:.3f} "
          f"CAB={r['cab']['rms_core_dB']:.3f} dB; power "
          f"ghost={r['ghost']['power_ratio']:.4f} "
          f"CAB={r['cab']['power_ratio']:.4f} "
          f"ref={r['reference']['power_ratio']:.4f}", flush=True)
print("wrote exp17_3d_range_duct.json and exp17_3d_range_duct.png", flush=True)
