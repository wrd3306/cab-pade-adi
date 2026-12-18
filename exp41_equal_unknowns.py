# -*- coding: utf-8 -*-
"""exp41 -- equal-unknowns comparison of the CAB and a stretched cap.

Two prescribed total row counts are used in the shallow evaporation duct
(30 m, 50 M-units, 1 GHz, 5 km, dz = 0.05 m, dx = 10 m, antenna 10 m):

  * N_tot = 2080: the 100 m-top working grid plus 80 rows.  The CAB and the
    ghost row use all 2080 rows as physical rows (top 104 m); a cap with N_c
    rows uses 2080 - N_c physical rows plus N_c absorbing rows.  This is the
    equal-unknowns counterpart of the 100 m-top comparison of exp24.
  * N_tot = 8080: the 8000-row production grid plus 80 rows.  The CAB and the
    ghost row use 8080 physical rows (top 404 m); the 80-row cap uses 8000
    physical rows plus its 80 cap rows.  At this height the top is far above
    the trapping layer.

The reference is the odd-extended split-step Fourier solution on a taller
domain (300 m for N_tot = 2080 and 600 m for N_tot = 8080), so it is
independent of the ADI marcher and of the closure.  The 50 km counterpart of the
N_tot = 2080 pair is also run.

Flat-beam reflection at 5/15/30 deg for cap 80 is measured here on the same
10 m-waist beam as exp9/exp35; the other closures are read from exp9/exp40.

Output: data/exp41_equal_unknowns.json.
"""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp41_equal_unknowns.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
Z_ANT, WAIST = 10.0, 8.0
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in
                         zip(r["c_re"], r["c_im"])]) for r in DES}
EXP9 = json.load(open(os.path.join(DAT, "exp9_cab_audit.json")))["angle_sweep"]
EXP40 = json.load(open(os.path.join(DAT, "exp40_baselines.json")))


def beam_for(z, theta=0.0):
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((z - Z_ANT) / WAIST) ** 2) * np.exp(1j * kz * z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def run_case(boundary, nz_phys, ncap=0, m=4, rmax=5000.0, zref=300.0):
    """One duct march; returns the final field and its physical grid."""
    z = np.arange(nz_phys) * DZ
    n2 = pc.evaporation_duct(z, 30.0, 50e-6) ** 2
    u = beam_for(z)
    if boundary == "ghost":
        m_ = pc.PE2D(K0, DZ, nz_phys, DX, n2=n2, top="robin", alpha0=K0)
    elif boundary == "cab":
        m_ = PE2DCAB(K0, DZ, nz_phys, DX, CAB[m], n2=n2)
    elif boundary == "cap":
        m_ = PE2DStretched(K0, DZ, nz_phys, DX, ncap=ncap, n2=n2,
                           atten_neper=12.0)
        u = np.concatenate([u, np.zeros(ncap, dtype=complex)])
    else:
        raise ValueError(boundary)
    nst = int(round(rmax / DX))
    t0 = time.time()
    for _ in range(nst):
        u = m_.step(u)
    wall = time.time() - t0
    return u, z, nst, wall


def main():
    t00 = time.time()
    out = {"config": {"f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX,
                      "duct_m": 30.0, "duct_strength_M_units": 50.0,
                      "z_antenna_m": Z_ANT, "waist_m": WAIST,
                      "alpha_rule": "alpha=k0 for the ghost row",
                      "cap_atten_neper": 12.0},
           "notes": [
               "N_tot is the total number of vertical rows (physical + cap).",
               "CAB m=4 adds no row; the equal-unknowns partner of an N_c-row "
               "cap is the CAB on N_tot physical rows.",
               "The reference is the odd-extended SSFT on a taller domain and "
               "does not use the ADI marcher.",
               "Core mask: z <= 40 m and reference loss > -40 dB; full mask: "
               "z <= 100 m and reference loss > -40 dB."],
           "equal_unknowns": {}, "reflection": {}, "wall_s": {}}

    # =====================================================================
    # N_tot = 2080, 5 km
    # =====================================================================
    rmax = 5000.0
    zref = 300.0
    NREF = int(round(zref / DZ))
    zr = np.arange(NREF) * DZ
    n2r = pc.evaporation_duct(zr, 30.0, 50e-6) ** 2
    u0r = beam_for(zr)
    peak = float(np.max(np.abs(u0r)))
    p0 = float(np.sum(np.abs(u0r) ** 2))
    t0 = time.time()
    ref = pc.SSFTDirichlet(K0, DZ, NREF, DX, n2=n2r, ntaper=200)
    uref, _ = ref.run(u0r, int(round(rmax / DX)))
    dref = pc.to_db(uref, peak)
    core = (zr <= 40.0) & (dref > -40.0)
    full = (zr <= 100.0) & (dref > -40.0)
    out["reference"] = {
        "zref_m": zref, "Nz_ref": NREF, "range_m": rmax,
        "power_ratio": float(np.sum(np.abs(uref) ** 2) / p0),
        "n_core": int(core.sum()), "n_full": int(full.sum()),
        "wall_s": time.time() - t0}
    print(f"reference 300 m: core {core.sum()} full {full.sum()} "
          f"({time.time()-t0:.1f}s)", flush=True)

    cases = [
        ("N2080_ghost", "ghost", 2080, 0, 4),
        ("N2080_cab2", "cab", 2080, 0, 2),
        ("N2080_cab4", "cab", 2080, 0, 4),
        ("N2080_cab6", "cab", 2080, 0, 6),
        ("N2080_cap20", "cap", 2060, 20, 4),
        ("N2080_cap40", "cap", 2040, 40, 4),
        ("N2080_cap80", "cap", 2000, 80, 4),
    ]
    group = {}
    for tag, boundary, nzp, nc, m in cases:
        u, z, nst, wall = run_case(boundary, nzp, nc, m, rmax, zref)
        up = u[:nzp]
        d = pc.to_db(up, peak)
        dref_sub = dref[:nzp]
        core_m = (z <= 40.0) & (dref_sub > -40.0)
        full_m = (z <= 100.0) & (dref_sub > -40.0)
        rec = {"boundary": boundary, "m": m if boundary == "cab" else None,
               "Ntot": nzp + nc, "Nz_phys": nzp, "ncap": nc,
               "top_phys_m": float((nzp - 1) * DZ),
               "rms_core_dB": float(np.sqrt(np.mean(
                   (d[core_m] - dref_sub[core_m]) ** 2))),
               "rms_full_dB": float(np.sqrt(np.mean(
                   (d[full_m] - dref_sub[full_m]) ** 2))),
               "power_ratio": float(np.sum(np.abs(up) ** 2) / p0),
               "max_amp_final": float(np.max(np.abs(up))),
               "wall_s": wall, "nsteps": nst}
        group[tag] = rec
        print(f"  {tag:12s} Ntot={rec['Ntot']} phys_top={rec['top_phys_m']:.2f} m "
              f"core {rec['rms_core_dB']:.3f} full {rec['rms_full_dB']:.3f} "
              f"power {rec['power_ratio']:.4f} ({wall:.1f}s)", flush=True)
    out["equal_unknowns"]["N2080_5km"] = group

    # =====================================================================
    # N_tot = 2080, 50 km (engineering case)
    # =====================================================================
    rmax = 50000.0
    zref = 300.0
    t0 = time.time()
    u0r = beam_for(zr)
    p0 = float(np.sum(np.abs(u0r) ** 2))
    ref = pc.SSFTDirichlet(K0, DZ, NREF, DX, n2=n2r, ntaper=200)
    uref, _ = ref.run(u0r, int(round(rmax / DX)))
    dref = pc.to_db(uref, peak)
    core = (zr <= 40.0) & (dref > -40.0)
    full = (zr <= 100.0) & (dref > -40.0)
    out["reference_50km"] = {
        "zref_m": zref, "range_m": rmax,
        "power_ratio": float(np.sum(np.abs(uref) ** 2) / p0),
        "n_core": int(core.sum()), "n_full": int(full.sum()),
        "wall_s": time.time() - t0}
    print(f"reference 300 m, 50 km: core {core.sum()} full {full.sum()} "
          f"({time.time()-t0:.1f}s)", flush=True)
    group50 = {}
    for tag, boundary, nzp, nc, m in [
            ("N2080_ghost", "ghost", 2080, 0, 4),
            ("N2080_cab4", "cab", 2080, 0, 4),
            ("N2080_cap80", "cap", 2000, 80, 4)]:
        u, z, nst, wall = run_case(boundary, nzp, nc, m, rmax, zref)
        up = u[:nzp]
        d = pc.to_db(up, peak)
        dref_sub = dref[:nzp]
        core_m = (z <= 40.0) & (dref_sub > -40.0)
        full_m = (z <= 100.0) & (dref_sub > -40.0)
        rec = {"boundary": boundary, "m": m if boundary == "cab" else None,
               "Ntot": nzp + nc, "Nz_phys": nzp, "ncap": nc,
               "top_phys_m": float((nzp - 1) * DZ),
               "rms_core_dB": float(np.sqrt(np.mean(
                   (d[core_m] - dref_sub[core_m]) ** 2))),
               "rms_full_dB": float(np.sqrt(np.mean(
                   (d[full_m] - dref_sub[full_m]) ** 2))),
               "power_ratio": float(np.sum(np.abs(up) ** 2) / p0),
               "max_amp_final": float(np.max(np.abs(up))),
               "wall_s": wall, "nsteps": nst}
        group50[tag] = rec
        print(f"  50 km {tag:12s}: core {rec['rms_core_dB']:.3f} "
              f"full {rec['rms_full_dB']:.3f} ({wall:.1f}s)", flush=True)
    out["equal_unknowns"]["N2080_50km"] = group50

    # =====================================================================
    # N_tot = 8080, 5 km (400 m-top production grid)
    # =====================================================================
    rmax = 5000.0
    zref = 600.0
    NREF6 = int(round(zref / DZ))
    zr6 = np.arange(NREF6) * DZ
    n2r6 = pc.evaporation_duct(zr6, 30.0, 50e-6) ** 2
    u0r6 = beam_for(zr6)
    peak6 = float(np.max(np.abs(u0r6)))
    p06 = float(np.sum(np.abs(u0r6) ** 2))
    t0 = time.time()
    ref6 = pc.SSFTDirichlet(K0, DZ, NREF6, DX, n2=n2r6, ntaper=200)
    uref6, _ = ref6.run(u0r6, int(round(rmax / DX)))
    dref6 = pc.to_db(uref6, peak6)
    core6 = (zr6 <= 40.0) & (dref6 > -40.0)
    full6 = (zr6 <= 100.0) & (dref6 > -40.0)
    out["reference_8080"] = {
        "zref_m": zref, "range_m": rmax,
        "power_ratio": float(np.sum(np.abs(uref6) ** 2) / p06),
        "n_core": int(core6.sum()), "n_full": int(full6.sum()),
        "wall_s": time.time() - t0}
    print(f"reference 600 m: core {core6.sum()} full {full6.sum()} "
          f"({time.time()-t0:.1f}s)", flush=True)
    group8 = {}
    for tag, boundary, nzp, nc, m in [
            ("N8080_ghost", "ghost", 8080, 0, 4),
            ("N8080_cab4", "cab", 8080, 0, 4),
            ("N8080_cap80", "cap", 8000, 80, 4)]:
        u, z, nst, wall = run_case(boundary, nzp, nc, m, rmax, zref)
        up = u[:nzp]
        d = pc.to_db(up, peak6)
        dref_sub = dref6[:nzp]
        core_m = (z <= 40.0) & (dref_sub > -40.0)
        full_m = (z <= 100.0) & (dref_sub > -40.0)
        rec = {"boundary": boundary, "m": m if boundary == "cab" else None,
               "Ntot": nzp + nc, "Nz_phys": nzp, "ncap": nc,
               "top_phys_m": float((nzp - 1) * DZ),
               "rms_core_dB": float(np.sqrt(np.mean(
                   (d[core_m] - dref_sub[core_m]) ** 2))),
               "rms_full_dB": float(np.sqrt(np.mean(
                   (d[full_m] - dref_sub[full_m]) ** 2))),
               "power_ratio": float(np.sum(np.abs(up) ** 2) / p06),
               "max_amp_final": float(np.max(np.abs(up))),
               "wall_s": wall, "nsteps": nst}
        group8[tag] = rec
        print(f"  {tag:12s} Ntot={rec['Ntot']} phys_top={rec['top_phys_m']:.1f} m "
              f"core {rec['rms_core_dB']:.3f} full {rec['rms_full_dB']:.3f} "
              f"({wall:.1f}s)", flush=True)
    out["equal_unknowns"]["N8080_5km"] = group8

    # =====================================================================
    # flat-beam reflection at 5/15/30 deg, cap 80 (80 rows, A=12 neper)
    # =====================================================================
    refl = {}
    zf = np.arange(2000) * DZ
    for th in (5, 15, 30):
        kz = K0 * np.sin(np.deg2rad(th))
        u = np.exp(-((zf - 50.0) / 10.0) ** 2) * np.exp(1j * kz * zf)
        u = u.astype(complex)
        u[0] = 0.0
        p0f = float(np.sum(np.abs(u) ** 2))
        u = np.concatenate([u, np.zeros(80, dtype=complex)])
        m_ = PE2DStretched(K0, DZ, 2000, 0.125, ncap=80, atten_neper=12.0)
        nst = int(round(((100.0 + 40.0 - 50.0) / np.tan(np.deg2rad(th))) / 0.125))
        for _ in range(nst):
            u = m_.step(u)
        pr = float(np.sum(np.abs(u[:2000]) ** 2) / p0f)
        refl[f"cap80_{th}"] = {"theta": th, "R_meas": float(np.sqrt(pr)),
                               "power_res": pr, "nsteps": nst}
        print(f"  cap80 flat beam {th}: R={np.sqrt(pr):.4e}", flush=True)
    # the other closures from exp35 (ghost, CAB m=4) and exp40 (CAB m=2)
    E35 = json.load(open(os.path.join(DAT, "exp35_dtn_benchmark.json")))["runs"]
    for th in (5, 15, 30):
        refl[f"ghost_k0_{th}"] = {"theta": th,
                                  "R_meas": float(E35[f"ghost_{th}"]["R_meas"])}
        refl[f"cab4_{th}"] = {"theta": th,
                              "R_meas": float(E35[f"cab4_{th}"]["R_meas"])}
        refl[f"cab2_{th}"] = {
            "theta": th,
            "R_meas": float(EXP40["measured"][f"cab2_{th}"]["R_meas"])}
        refl[f"tuned_{th}"] = {
            "theta": th,
            "R_meas": float(EXP40["measured"][f"tuned_{th}"]["R_meas"])}
    out["reflection"] = refl
    out["wall_s"]["total"] = time.time() - t00

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT} in {time.time()-t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
