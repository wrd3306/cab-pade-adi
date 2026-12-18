# -*- coding: utf-8 -*-
"""exp27 -- reference spread at the working grid.

The duct comparison of Section VI-F (Zmax = 100 m, dz = 0.05 m, 5 km) is
scored against one reference, the odd-extended split-step Fourier march.  The
quoted 0.48 dB ghost-versus-CAB difference may be below the resolution of that
reference, so this experiment measures the spread of the reference itself at
the same grid.

Three independent references, on the same grid as the duct comparison:

  (i)   single-domain SSFT (PEC projection, cos^2 taper at the top);
  (ii)  odd-extended SSFT (odd mirror about z = 0, cos^2 taper at both far
        ends of the doubled domain);
  (iii) tall domain of twice the height closed by a 200-row stretched cap
        above its top (no Fourier taper).

For the shallow (Zmax = 100 m) and the deep (Zmax = 800 m) cases of the paper.
For each reference: core RMS of the ghost row and of the CAB m = 4, faithful
to the paper's masks (z <= 40 m, reference above -40 dB); pairwise dB RMS
between the references themselves; and the ghost-minus-CAB difference
evaluated *within the same reference* (the reference-independent quantity)
with the spread of that difference over the three references as the error bar.

Range 5 km, dx = 10 m, evaporation duct 30 m / 50 ppm, antenna 10 m,
waist 8 m -- the configuration of Section VI-F.

Output: ``data/exp27_reference_spread.json``."""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
OUT = os.path.join(DAT, "exp27_reference_spread.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
RMAX = 5000.0
Z_ANT, WAIST = 10.0, 8.0
DUCT_H, DUCT_S = 30.0, 50e-6
NTAPER = 200
NCAP_TALL = 200
ZMAX_LIST = {"shallow": 100.0, "deep": 800.0}

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = np.array([complex(a, b) for a, b in
                 zip(next(r for r in DES if r["m"] == 4)["c_re"],
                     next(r for r in DES if r["m"] == 4)["c_im"])])

out = {"config": {
    "f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "range_m": RMAX,
    "duct_height_m": DUCT_H, "duct_strength_ppm": 50.0,
    "z_antenna_m": Z_ANT, "waist_m": WAIST,
    "ntaper": NTAPER, "tall_cap_rows": NCAP_TALL,
    "alpha_rule": "alpha = k0 (ghost row, corrected assembly)", "cab_m": 4,
    "nsteps": int(round(RMAX / DX)),
    "masks": {"core_z_max_m": 40.0, "dB_floor": -40.0}},
    "reference_power": {}, "pairwise_reference_rms_dB": {},
    "cases": {}, "wall_s": {}}



class PE2DGhostFixed(pc.PE2D):
    """First-order ghost row with the banded coupling A[N-2,N-1] retained.

The alternative ``top="robin"`` patch zeroed ``ab[0,-1]``, which in
    ``solve_banded`` storage is A[N-2,N-1], decoupling the top row from the row
    below and making the row unstable.  Restoring that one entry assembles the
    relation exactly as PE2DCAB does for m=2.
    """

    def _patch(self, ab, cL, alpha):
        ab = super()._patch(ab, cL, alpha)
        ab[0, -1] = cL * self.Dz
        return ab
def core_mask(dref, z):
    return (z <= 40.0) & (dref > -40.0)


def metrics(u, dref, peak, core):
    d = pc.to_db(u, peak)
    return {"rms_core_dB": float(np.sqrt(np.mean((d[core] - dref[core]) ** 2))),
            "mean_offset_core_dB": float(np.mean(d[core] - dref[core])),
            "rms_full_dB": float(np.sqrt(np.mean((d - dref) ** 2))),
            "n_core": int(core.sum())}


def main():
    t00 = time.time()
    for tag, zmax in ZMAX_LIST.items():
        nz = int(round(zmax / DZ))
        z = np.arange(nz) * DZ
        n2 = pc.evaporation_duct(z, DUCT_H, DUCT_S) ** 2
        nstep = int(round(RMAX / DX))
        print(f"\n== {tag}: Zmax={zmax:g} m, Nz={nz}, {nstep} steps ==",
              flush=True)

        march0 = pc.PE2D(K0, DZ, nz, DX, n2=n2)
        u0 = march0.initial_field(z, Z_ANT, WAIST)
        peak = float(np.max(np.abs(u0)))
        p0 = float(np.sum(np.abs(u0) ** 2))

        # ---------------- three references -------------------------------
        refs = {}
        t0 = time.time()
        m = pc.SSFT(K0, DZ, nz, DX, n2=n2, ntaper=NTAPER, Zs=0.0)
        u, _ = m.run(u0, nstep)
        refs["single_domain_ssft"] = u
        print(f"  ref single-domain SSFT ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        m = pc.SSFTDirichlet(K0, DZ, nz, DX, n2=n2, ntaper=NTAPER)
        u, _ = m.run(u0, nstep)
        refs["odd_extended_ssft"] = u
        print(f"  ref odd-extended SSFT ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        nz_tall = 2 * nz
        zt = np.arange(nz_tall) * DZ
        n2t = pc.evaporation_duct(zt, DUCT_H, DUCT_S) ** 2
        m = PE2DStretched(K0, DZ, nz_tall, DX, ncap=NCAP_TALL, n2=n2t,
                          atten_neper=12.0)
        ut = m.initial_field(zt, Z_ANT, WAIST)
        for _ in range(nstep):
            ut = m.step(ut)
        refs["tall_cap"] = ut[:nz].copy()
        print(f"  ref tall {2*zmax:g} m + {NCAP_TALL}-row cap "
              f"({time.time()-t0:.1f}s)", flush=True)

        drefs = {k: pc.to_db(v, peak) for k, v in refs.items()}
        out["reference_power"][tag] = {
            k: float(np.sum(np.abs(v) ** 2) / p0) for k, v in refs.items()}

        # ---------------- reference-versus-reference spread ---------------
        names = list(refs)
        pair = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = drefs[names[i]], drefs[names[j]]
                mask = core_mask(a, z) & core_mask(b, z)
                pair[f"{names[i]}|{names[j]}"] = {
                    "rms_core_dB": float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))),
                    "mean_offset_dB": float(np.mean(a[mask] - b[mask])),
                    "max_abs_dB": float(np.max(np.abs(a[mask] - b[mask]))),
                    "n_core": int(mask.sum())}
        out["pairwise_reference_rms_dB"][tag] = pair
        for k, v in pair.items():
            print(f"  ref pair {k}: core RMS {v['rms_core_dB']:.3f} dB, "
                  f"offset {v['mean_offset_dB']:+.2f} dB", flush=True)

        # ---------------- ghost and CAB against each reference ------------
        fields = {}
        for kind in ("ghost", "cab"):
            t0 = time.time()
            if kind == "cab":
                mm = PE2DCAB(K0, DZ, nz, DX, CAB4, n2=n2)
            else:
                mm = PE2DGhostFixed(K0, DZ, nz, DX, n2=n2, top="robin", alpha0=K0)
            uu, _ = mm.run(u0, nstep)
            fields[kind] = uu
            print(f"  {kind} run ({time.time()-t0:.1f}s)", flush=True)

        case = {"Zmax_m": zmax, "Nz": nz,
                "launch_peak": peak, "nsteps": nstep,
                "reference": {}, "difference_ghost_minus_cab": {}}
        for rname in names:
            dref = drefs[rname]
            core = core_mask(dref, z)
            row = {"n_core": int(core.sum())}
            for kind in ("ghost", "cab"):
                row[kind] = metrics(fields[kind], dref, peak, core)
                row[kind]["power_ratio"] = float(
                    np.sum(np.abs(fields[kind]) ** 2) / p0)
            row["delta_core_dB"] = (row["ghost"]["rms_core_dB"]
                                    - row["cab"]["rms_core_dB"])
            case["reference"][rname] = row
        deltas = [v["delta_core_dB"] for v in case["reference"].values()]
        raw_rms = [v["ghost"]["rms_core_dB"] for v in case["reference"].values()]
        cab_rms = [v["cab"]["rms_core_dB"] for v in case["reference"].values()]
        case["difference_ghost_minus_cab"] = {
            "per_reference_dB": {k: v["delta_core_dB"]
                                 for k, v in case["reference"].items()},
            "mean_dB": float(np.mean(deltas)),
            "spread_dB": float(max(deltas) - min(deltas)),
            "half_spread_dB": float(0.5 * (max(deltas) - min(deltas))),
            "ghost_rms_range_dB": [float(min(raw_rms)), float(max(raw_rms))],
            "cab_rms_range_dB": [float(min(cab_rms)), float(max(cab_rms))],
        }
        for k, v in case["reference"].items():
            print(f"  vs {k:20s}: ghost {v['ghost']['rms_core_dB']:.3f} dB, "
                  f"CAB {v['cab']['rms_core_dB']:.3f} dB, "
                  f"delta {v['delta_core_dB']:+.3f} dB", flush=True)
        out["cases"][tag] = case
        out["wall_s"][tag] = time.time() - t00
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
        print(f"  -> {tag} delta (ghost - CAB) = "
              f"{case['difference_ghost_minus_cab']['mean_dB']:+.3f} "
              f"+/- {case['difference_ghost_minus_cab']['half_spread_dB']:.3f} dB",
              flush=True)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")


if __name__ == "__main__":
    main()
