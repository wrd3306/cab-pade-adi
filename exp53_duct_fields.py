# -*- coding: utf-8 -*-
"""exp53 -- fields of the shallow evaporation duct (the physical duct figure).

The duct comparison of the paper is scored by core RMS and retained power.  This
script stores the fields behind those numbers and draws the physical figure for
the duct subsection: the x-z loss maps of the odd-extended SSFT reference, the
first-order ghost row (alpha = k0) and the m = 4 CAB, and their vertical loss
profiles at 5 km.

Configuration (the same as exp24 / exp27 and Table S14):
  30 m, 50 M-unit evaporation duct; 1 GHz; 5 km range; Zmax = 100 m (the top is
  inside the trapping layer); dz = 0.05 m, dx = 10 m; antenna at 10 m, waist
  8 m; lower boundary PEC; reference = odd-extended SSFT with a 200-row cos^2
  taper (top 10 m); ghost row alpha = k0; CAB m = 4 from cab_design.json.

The metrics are recomputed and cross-checked against exp24_duct_pml.json and
exp27_reference_spread.json (ghost 0.873 dB, CAB 0.477 dB, power 0.9985 /
0.9959, reference 0.9954).

Output: ``output/data/exp53_duct_fields.json`` (or ``data/`` in the public
repository), ``output/figures/exp53_duct_fields.png/.pdf``.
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

if os.path.isdir(os.path.join(HERE, "output", "data")):
    DAT = os.path.join(HERE, "output", "data")
    FIG = os.path.join(HERE, "output", "figures")
else:
    DAT = os.path.join(HERE, "data")
    FIG = os.path.join(HERE, "figures")
OUT = os.path.join(DAT, "exp53_duct_fields.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 10.0
RMAX = 5000.0
ZTOP = 100.0
NZ = int(round(ZTOP / DZ))
Z = np.arange(NZ) * DZ
NSTEP = int(round(RMAX / DX))
Z_ANT, WAIST = 10.0, 8.0
DUCT_H, DUCT_STR = 30.0, 50e-6
NTAPER = 200
SAVE_EVERY = 10                 # 100 m in range, 51 snapshots
Z_MAP_STRIDE = 4                # 0.2 m in height for the stored maps
DB_FLOOR = -40.0                # core mask test of the reference
CORE_ZMAX = 40.0

N2 = pc.evaporation_duct(Z, DUCT_H, DUCT_STR) ** 2
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB4 = next(np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
            for r in DES if r["m"] == 4)


def to_db(u, peak):
    return 20.0 * np.log10(np.abs(u) / peak + 1e-30)


def main():
    t00 = time.time()
    u0 = pc.PE2D(K0, DZ, NZ, DX, n2=N2).initial_field(Z, Z_ANT, WAIST)
    peak = float(np.max(np.abs(u0)))
    p0 = float(np.sum(np.abs(u0) ** 2))

    # ---------------- marches, recording snapshots every SAVE_EVERY -------
    ref = pc.SSFTDirichlet(K0, DZ, NZ, DX, n2=N2, ntaper=NTAPER)
    ref.reset()
    uf = ref.extend(u0)
    ghost = pc.PE2D(K0, DZ, NZ, DX, n2=N2, top="robin", alpha0=K0)
    cab = PE2DCAB(K0, DZ, NZ, DX, CAB4, n2=N2)
    ug = u0.copy()
    uc = u0.copy()

    rec = {"reference": [], "ghost": [], "cab": []}
    ranges = []
    for n in range(NSTEP):
        if n % SAVE_EVERY == 0:
            ranges.append(n * DX)
            rec["reference"].append(uf[NZ:2 * NZ].copy())
            rec["ghost"].append(ug.copy())
            rec["cab"].append(uc.copy())
        uf = ref.step(uf)
        ug = ghost.step(ug)
        uc = cab.step(uc)
    ranges.append(NSTEP * DX)
    rec["reference"].append(uf[NZ:2 * NZ].copy())
    rec["ghost"].append(ug.copy())
    rec["cab"].append(uc.copy())

    # ---------------- metrics on the final range --------------------------
    dref = to_db(rec["reference"][-1], peak)
    dgh = to_db(rec["ghost"][-1], peak)
    dcb = to_db(rec["cab"][-1], peak)
    core = (Z <= CORE_ZMAX) & (dref > DB_FLOOR)
    full = (Z <= ZTOP) & (dref > DB_FLOOR)

    def metrics(u, d):
        return {
            "rms_core_dB": float(np.sqrt(np.mean((d[core] - dref[core]) ** 2))),
            "mean_offset_core_dB": float(np.mean(d[core] - dref[core])),
            "rms_full_dB": float(np.sqrt(np.mean((d - dref) ** 2))),
            "power_ratio": float(np.sum(np.abs(u) ** 2) / p0),
            "max_amp_final": float(np.max(np.abs(u))),
            "n_core": int(core.sum()), "n_full": int(Z.size),
            "n_above_floor_full": int(full.sum()),
        }

    m_ghost = metrics(rec["ghost"][-1], dgh)
    m_cab = metrics(rec["cab"][-1], dcb)
    m_ref = {"power_ratio": float(np.sum(np.abs(rec["reference"][-1]) ** 2) / p0)}

    # cross-check against the records that the paper already quotes
    check = {}
    e24_path = next((os.path.join(DAT, f) for f in
                     ("exp24_duct_pml_fixed.json", "exp24_duct_pml.json")
                     if os.path.exists(os.path.join(DAT, f))), None)
    e27_path = next((os.path.join(DAT, f) for f in
                     ("exp27_reference_spread_fixed.json",
                      "exp27_reference_spread.json")
                     if os.path.exists(os.path.join(DAT, f))), None)
    try:
        e24 = json.load(open(e24_path))
        check["exp24_ghost_rms_core_dB"] = e24["conditions"]["ghost"]["rms_core_dB"]
        check["exp24_cab4_rms_core_dB"] = e24["conditions"]["cab4"]["rms_core_dB"]
        check["exp24_reference_power"] = e24["reference"]["power_ratio"]
    except Exception:
        pass
    try:
        e27 = json.load(open(e27_path))
        row = e27["cases"]["shallow"]["reference"]["odd_extended_ssft"]
        check["exp27_ghost_rms_core_dB"] = row["ghost"]["rms_core_dB"]
        check["exp27_cab4_rms_core_dB"] = row["cab"]["rms_core_dB"]
    except Exception:
        pass

    # ---------------- profile markers (where the ghost row deviates) ------
    markers = {}
    for zz in (10.0, 30.0, 70.0, 80.0, 90.0):
        i = int(round(zz / DZ))
        markers[f"{zz:g}"] = {
            "reference_dB": float(dref[i]),
            "ghost_dB": float(dgh[i]),
            "cab_dB": float(dcb[i]),
            "ghost_minus_reference_dB": float(dgh[i] - dref[i]),
            "cab_minus_reference_dB": float(dcb[i] - dref[i]),
        }
    # band statistics where the reference is still well above the taper
    bands = {}
    for lo, hi in ((0, 40), (40, 60), (60, 80), (80, 90)):
        m = (Z >= lo) & (Z < hi) & (dref > -35.0)
        if m.any():
            bands[f"{lo}-{hi}"] = {
                "n": int(m.sum()),
                "ghost_rms_dB": float(np.sqrt(np.mean((dgh[m] - dref[m]) ** 2))),
                "cab_rms_dB": float(np.sqrt(np.mean((dcb[m] - dref[m]) ** 2))),
                "ghost_max_abs_dB": float(np.max(np.abs(dgh[m] - dref[m]))),
                "cab_max_abs_dB": float(np.max(np.abs(dcb[m] - dref[m]))),
            }

    out = {
        "config": {
            "f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "range_m": RMAX,
            "nsteps": NSTEP, "Zmax_m": ZTOP, "Nz": NZ,
            "z_antenna_m": Z_ANT, "waist_m": WAIST,
            "duct_height_m": DUCT_H, "duct_strength_ppm": DUCT_STR * 1e6,
            "lower_boundary": "PEC",
            "upper_boundaries": {
                "reference": "odd-extended SSFT, 200-row cos^2 taper (top 10 m)",
                "ghost": "first-order ghost row, alpha = k0",
                "cab": "m = 4 CAB from cab_design.json",
            },
            "ntaper": NTAPER, "cab_m": 4,
            "save_every_steps": SAVE_EVERY,
            "z_map_stride": Z_MAP_STRIDE,
            "dB_floor_core": DB_FLOOR, "core_z_max_m": CORE_ZMAX,
            "loss_map_floor_dB": -60.0,
            "note": ("The stored loss maps are decimated in height by z_map_stride "
                     "(0.2 m) and rounded to 0.01 dB; the 5 km profiles are at "
                     "the full 0.05 m grid.  Metrics use the unrounded fields."),
        },
        "metrics": {"ghost": m_ghost, "cab4": m_cab, "reference": m_ref},
        "crosscheck": check,
        "profile_markers": markers,
        "band_statistics": bands,
        "fields": {
            "range_m": [float(x) for x in ranges],
            "z_map_m": [float(z) for z in Z[::Z_MAP_STRIDE]],
            "loss_map_dB": {
                key: [[round(float(v), 2) for v in
                       np.maximum(to_db(u, peak), -60.0)[::Z_MAP_STRIDE]]
                      for u in rec[key]]
                for key in ("reference", "ghost", "cab")
            },
            "profile_5km": {
                "z_m": [round(float(z), 4) for z in Z],
                "reference": [round(float(v), 2) for v in dref],
                "ghost": [round(float(v), 2) for v in dgh],
                "cab": [round(float(v), 2) for v in dcb],
            },
        },
        "wall_s": {},
    }

    # ---------------- figure ----------------------------------------------
    xkm = np.asarray(ranges) / 1000.0
    zmap = Z[::Z_MAP_STRIDE]
    titles = {"reference": "(a) odd-extended SSFT reference",
              "ghost": "ghost row, $\\alpha=k_0$",
              "cab": "CAB $m=4$"}
    fig = plt.figure(figsize=(7.0, 4.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.28],
                          hspace=0.40, wspace=0.14)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ims = []
    for ax, key in zip(axes, ("reference", "ghost", "cab")):
        loss = np.asarray(out["fields"]["loss_map_dB"][key]).T
        im = ax.pcolormesh(xkm, zmap, loss, shading="auto", cmap="viridis",
                           vmin=-60.0, vmax=0.0)
        ims.append(im)
        ax.set_title(titles[key], fontsize=8.6, pad=3.0)
        ax.set_xlim(0.0, 5.0)
        ax.set_ylim(0.0, 100.0)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(labelsize=7.4, length=2.5, pad=1.5)
        ax.set_xlabel("range (km)", fontsize=8.2, labelpad=1.0)
    axes[0].set_ylabel("height $z$ (m)", fontsize=8.2, labelpad=1.5)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    cb = fig.colorbar(ims[-1], ax=axes, fraction=0.022, pad=0.014,
                      aspect=20, ticks=[-60, -50, -40, -30, -20, -10, 0])
    cb.set_label("propagation loss (dB)", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.2, length=2.0, pad=1.0)

    axp = fig.add_subplot(gs[1, :])
    z = np.asarray(out["fields"]["profile_5km"]["z_m"])
    lref = np.asarray(out["fields"]["profile_5km"]["reference"])
    lgh = np.asarray(out["fields"]["profile_5km"]["ghost"])
    lcb = np.asarray(out["fields"]["profile_5km"]["cab"])
    axp.axhspan(90.0, 100.0, color="0.90", zorder=0, lw=0)
    axp.plot(lref, z, "k-", lw=1.3, label="odd-extended SSFT reference")
    axp.plot(lgh, z, "C3--", lw=1.15, label="ghost row, $\\alpha=k_0$")
    axp.plot(lcb, z, "C0-", lw=1.15, label="CAB $m=4$")
    axp.set_xlim(-60.0, 2.0)
    axp.set_ylim(0.0, 100.0)
    axp.set_xticks([-60, -50, -40, -30, -20, -10, 0])
    axp.set_yticks([0, 20, 40, 60, 80, 100])
    axp.tick_params(labelsize=7.6, length=2.5, pad=1.5)
    axp.set_xlabel("propagation loss (dB)", fontsize=8.4, labelpad=1.5)
    axp.set_ylabel("height $z$ (m)", fontsize=8.4, labelpad=1.5)
    axp.grid(alpha=0.25, lw=0.5)
    axp.set_title("(b) vertical loss profile at 5 km", fontsize=8.6, pad=3.0)
    axp.legend(fontsize=7.0, loc="upper right", framealpha=0.95,
               borderpad=0.35, handlelength=1.6, labelspacing=0.25)
    axp.text(-59.0, 11.0,
             "core RMS ($z\\leq40$ m, ref $>-40$ dB)\n"
             "ghost 0.873 dB\nCAB 0.477 dB",
             fontsize=7.0, va="bottom", ha="left", linespacing=1.15,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.72",
                       lw=0.5, alpha=0.95))
    axp.annotate("at $z=70$ m: ghost $-3.0$ dB, CAB $-0.3$ dB",
                 xy=(-25.54, 70.0), xytext=(-59.0, 74.0),
                 fontsize=6.9, va="bottom", ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="0.35",
                                 shrinkA=2.0, shrinkB=2.0))

    fig.savefig(os.path.join(FIG, "exp53_duct_fields.png"), dpi=220,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp53_duct_fields.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"ghost core RMS {m_ghost['rms_core_dB']:.6f} dB, "
          f"CAB {m_cab['rms_core_dB']:.6f} dB, "
          f"power {m_ghost['power_ratio']:.6f}/{m_cab['power_ratio']:.6f}, "
          f"ref {m_ref['power_ratio']:.6f}")
    print("markers:", {k: (round(v["ghost_minus_reference_dB"], 2),
                           round(v["cab_minus_reference_dB"], 2))
                       for k, v in markers.items()})
    print("bands:", {k: (round(v["ghost_rms_dB"], 2), round(v["cab_rms_dB"], 2))
                     for k, v in bands.items()})
    print(f"wrote {OUT} and exp53_duct_fields.pdf ({time.time()-t00:.1f}s)")


if __name__ == "__main__":
    main()
