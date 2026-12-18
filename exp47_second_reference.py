# -*- coding: utf-8 -*-
"""exp47 -- equal-unknowns cap-versus-CAB under the second unbiased reference.

Table S9 of the supplementary shows that the ghost-minus-CAB difference at the
100 m top is 0.396 dB against the 300 m odd-extended SSFT reference and
0.705 dB against the tall-cap reference (200 m + 200 cap rows).  The
equal-unknowns comparison of exp41 (N_tot = 2080: CAB m=4 on 2080 physical
rows versus an 80-row cap on 2000 physical + 80 cap rows) was scored only
against the first of these.  This experiment repeats that comparison against
the second unbiased reference and adds the 4 m top-shift control:

  * cab4_2080  : CAB m=4, 2080 physical rows, top 103.95 m (equal unknowns);
  * cap80_2000 : 80-row cap, 2000 physical rows + 80 cap rows (equal unknowns);
  * cap80_2080 : 80-row cap, 2080 physical rows + 80 cap rows (equal top,
                 +80 unknowns): the 4 m top-shift control;
  * cap40_2040 : 40-row cap, 2040 physical rows + 40 cap rows (reference);
  * ghost_2080 : first-order ghost row, 2080 physical rows.

References: (i) 300 m odd-extended SSFT (same as exp41); (ii) 200 m physical
column closed by a 200-row stretched cap (the "tall cap" of exp27).

Output: data/exp47_second_reference.json.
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
OUT = os.path.join(DAT, "exp47_second_reference.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
RMAX = 5000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WAIST = 10.0, 8.0
DUCT_H, DUCT_S = 30.0, 50e-6
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = np.array([complex(a, b) for a, b in
                 zip(next(r for r in DES if r["m"] == 4)["c_re"],
                     next(r for r in DES if r["m"] == 4)["c_im"])])


def beam_for(z):
    u = (np.exp(-((z - Z_ANT) / WAIST) ** 2)).astype(complex)
    u[0] = 0.0
    return u


def run_case(boundary, nz_phys, ncap=0, m=4):
    z = np.arange(nz_phys) * DZ
    n2 = pc.evaporation_duct(z, DUCT_H, DUCT_S) ** 2
    u = beam_for(z)
    if boundary == "ghost":
        m_ = pc.PE2D(K0, DZ, nz_phys, DX, n2=n2, top="robin", alpha0=K0)
    elif boundary == "cab":
        m_ = PE2DCAB(K0, DZ, nz_phys, DX, CAB4, n2=n2)
    elif boundary == "cap":
        m_ = PE2DStretched(K0, DZ, nz_phys, DX, ncap=ncap, n2=n2,
                           atten_neper=12.0)
        u = np.concatenate([u, np.zeros(ncap, dtype=complex)])
    else:
        raise ValueError(boundary)
    t0 = time.time()
    for _ in range(NSTEP):
        u = m_.step(u)
    return u, time.time() - t0


def metrics(u, dref, peak, z, zmax_core=40.0, floor=-40.0):
    n = u.size
    zz = z[:n]
    ref = dref[:n]
    d = pc.to_db(u, peak)
    core = (zz <= zmax_core) & (ref > floor)
    full = (zz <= 100.0) & (ref > floor)
    return {"rms_core_dB": float(np.sqrt(np.mean((d[core] - ref[core]) ** 2))),
            "rms_full_dB": float(np.sqrt(np.mean((d[full] - ref[full]) ** 2))),
            "mean_offset_core_dB": float(np.mean(d[core] - ref[core])),
            "n_core": int(core.sum()), "n_full": int(full.sum()),
            "power_ratio": float(np.sum(np.abs(u) ** 2) / P0)}


def main():
    t00 = time.time()
    # launch on the largest grid needed
    nz_ref_tall = 4000          # 200 m physical
    zt = np.arange(nz_ref_tall) * DZ
    n2t = pc.evaporation_duct(zt, DUCT_H, DUCT_S) ** 2

    z300 = np.arange(6000) * DZ
    n2r = pc.evaporation_duct(z300, DUCT_H, DUCT_S) ** 2
    u0r = beam_for(z300)
    global P0
    P0 = float(np.sum(np.abs(u0r) ** 2))
    peak = float(np.max(np.abs(u0r)))

    print("== references ==", flush=True)
    t0 = time.time()
    ref300 = pc.SSFTDirichlet(K0, DZ, 6000, DX, n2=n2r, ntaper=200)
    u300, _ = ref300.run(u0r, NSTEP)
    print(f"  odd-extended 300 m: {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    mtall = PE2DStretched(K0, DZ, nz_ref_tall, DX, ncap=200, n2=n2t,
                          atten_neper=12.0)
    ut = mtall.initial_field(zt, Z_ANT, WAIST)
    for _ in range(NSTEP):
        ut = mtall.step(ut)
    ut = ut[:nz_ref_tall]
    print(f"  tall cap 200 m + 200 rows: {time.time()-t0:.1f}s", flush=True)

    # reference metrics are compared on the first 2080 rows (104 m)
    nr = 2080
    zr = np.arange(nr) * DZ
    dref = {
        "odd_extended_300m": pc.to_db(u300[:nr], peak),
        "tall_cap_200m": pc.to_db(ut[:nr], peak),
    }
    out = {
        "config": {
            "f_Hz": 1e9, "k0": K0, "dz_m": DZ, "dx_m": DX, "range_m": RMAX,
            "nsteps": NSTEP, "duct_height_m": DUCT_H,
            "duct_strength_ppm": 50.0, "z_antenna_m": Z_ANT,
            "waist_m": WAIST, "reference_rows_compared": nr,
            "top_m": float((nr - 1) * DZ),
            "core_z_max_m": 40.0, "dB_floor": -40.0,
            "caps": "80-row cap at A=12 neper (same as exp39/exp41); "
                    "cap80_2080 is the 4 m top-shift control",
        },
        "references": {
            "odd_extended_300m": {"power_ratio": float(
                np.sum(np.abs(u300) ** 2) / P0)},
            "tall_cap_200m": {"power_ratio": float(
                np.sum(np.abs(ut) ** 2) / P0)},
        },
        "cases": {}, "differences": {}, "wall_s": {},
    }
    for k, v in out["references"].items():
        print(f"  ref {k}: retained power {v['power_ratio']:.4f}",
              flush=True)

    cases = [
        ("cab4_2080", "cab", 2080, 0),
        ("cap80_2000", "cap", 2000, 80),
        ("cap80_2080", "cap", 2080, 80),
        ("cap40_2040", "cap", 2040, 40),
        ("ghost_2080", "ghost", 2080, 0),
    ]
    for tag, boundary, nzp, nc in cases:
        u, wall = run_case(boundary, nzp, nc)
        up = u[:nzp]
        rec = {"boundary": boundary, "Nz_phys": nzp, "ncap": nc,
               "Ntot": nzp + nc, "top_m": float((nzp - 1) * DZ),
               "wall_s": wall}
        for rname, drefv in dref.items():
            rec[rname] = metrics(up, drefv, peak, zr)
        out["cases"][tag] = rec
        print(f"  {tag:11s} top={rec['top_m']:.2f} m: "
              f"odd-ext core {rec['odd_extended_300m']['rms_core_dB']:.3f} "
              f"full {rec['odd_extended_300m']['rms_full_dB']:.3f} | "
              f"tallcap core {rec['tall_cap_200m']['rms_core_dB']:.3f} "
              f"full {rec['tall_cap_200m']['rms_full_dB']:.3f} "
              f"({wall:.1f}s)", flush=True)

    # differences
    for rname in dref:
        cab = out["cases"]["cab4_2080"][rname]["rms_core_dB"]
        dif = {}
        for tag in ("cap80_2000", "cap80_2080", "cap40_2040"):
            dif[f"{tag}_minus_cab_dB"] = float(
                out["cases"][tag][rname]["rms_core_dB"] - cab)
        out["differences"][rname] = dif
        print(f"  {rname}: " + ", ".join(
            f"{k}={v:+.3f}" for k, v in dif.items()), flush=True)

    # the 4 m top shift for the 80-row cap, under each reference
    shift = {}
    for rname in dref:
        shift[rname] = float(
            out["cases"]["cap80_2080"][rname]["rms_core_dB"]
            - out["cases"]["cap80_2000"][rname]["rms_core_dB"])
    out["top_shift_4m_cap80_dB"] = shift
    print("  4 m top shift (cap80_2080 - cap80_2000): " + ", ".join(
        f"{k}={v:+.3f} dB" for k, v in shift.items()), flush=True)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
