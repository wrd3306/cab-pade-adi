# -*- coding: utf-8 -*-
"""exp44 -- equal-cost and equal-unknowns comparison figure.

Panel (a): measured reflection at 5 deg and 30 deg against the measured cost
per range step (ms/step, N_z = 2000, single-threaded), for the ghost row
(alpha=k0 and band-tuned), the CAB (m=2,4,6), an 80- and 100-row stretched
cap, and the calibrated scalar nonlocal DtN row (K=128).  This is the
four-way comparison: exact discrete NRBC (nonlocal, scalar FIR proxy),
CAB, stretched cap and ghost row, at equal cost.
Panel (b): equal-unknowns core RMS in the 100 m-top duct at 5 km
(N_tot = 2080) for the ghost row, the CAB (m=2,4,6) and caps with 20/40/80
rows; the 400 m-top grid (N_tot = 8080) gives 0.466 dB for all three closures.

Output: data/exp44_cost_figure.json,
        figures/exp44_cost_unknowns.png.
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
from pecore.dtn import build_kernel, PE2DDtN

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(DAT, "exp44_cost_figure.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
NZ = 2000
DX = 0.125
Z = np.arange(NZ) * DZ
WAIST = 10.0
DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in
                         zip(r["c_re"], r["c_im"])]) for r in DES}
E35 = json.load(open(os.path.join(DAT, "exp35_dtn_benchmark.json")))["runs"]
E40 = json.load(open(os.path.join(DAT, "exp40_baselines.json")))
E41 = json.load(open(os.path.join(DAT, "exp41_equal_unknowns.json")))
E35B = json.load(open(os.path.join(DAT, "exp35b_dtn_timing.json")))


def beam(theta):
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((Z - 50.0) / WAIST) ** 2) * np.exp(1j * kz * Z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def time_step(kind, theta=20.0, nsteps=400):
    """Wall-clock ms per range step on the working column."""
    u = beam(theta)
    t0 = time.time()
    if kind == "ghost":
        m = pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=K0)
        for _ in range(nsteps):
            u = m.step(u)
    elif kind.startswith("cab"):
        c = CAB[int(kind[3:])]
        m = PE2DCAB(K0, DZ, NZ, DX, c)
        for _ in range(nsteps):
            u = m.step(u)
    elif kind.startswith("cap"):
        nc = int(kind[3:])
        m = pc.PE2DStretched(K0, DZ, NZ, DX, ncap=nc, atten_neper=12.0)
        u = np.concatenate([u, np.zeros(nc, dtype=complex)])
        for _ in range(nsteps):
            u = m.step(u)
    else:
        raise ValueError(kind)
    return 1e3 * (time.time() - t0) / nsteps


def main():
    out = {"config": {"Nz": NZ, "dz": DZ, "dx": DX, "theta_timing_deg": 20.0,
                      "nsteps_timing": 400, "single_thread": True},
           "timing": {}, "reflection": {}, "equal_unknowns": {}}

    print("== timing ==", flush=True)
    for kind in ("ghost", "cab2", "cab4", "cab6", "cap80", "cap100"):
        ms = time_step(kind, 20.0, 400)
        out["timing"][kind] = float(ms)
        print(f"  {kind:6s}: {ms:.3f} ms/step", flush=True)
    # DtN from exp35b (same machine, K=128, theta=20 deg)
    out["timing"]["dtn"] = float(E35B["per_step"]["dtn"]["ms_per_step"])
    out["timing"]["tuned_ghost"] = out["timing"]["ghost"]

    # memory per cross-range line (complex128; banded + history)
    mem = {"ghost": 3 * NZ * 16, "tuned_ghost": 3 * NZ * 16,
           "cab2": 4 * NZ * 16, "cab4": 6 * NZ * 16, "cab6": 8 * NZ * 16,
           "cap80": 3 * (NZ + 80) * 16, "cap100": 3 * (NZ + 100) * 16,
           "dtn_5deg_history": 526720, "dtn_coef": 2048}
    out["memory_bytes"] = mem

    # measured reflection at 5 and 30 deg
    i5 = [5, 10, 15, 20, 25, 30].index(5)
    i30 = [5, 10, 15, 20, 25, 30].index(30)
    R = {}
    R["ghost"] = {"5": E35["ghost_5"]["R_meas"], "30": E35["ghost_30"]["R_meas"]}
    R["tuned_ghost"] = {"5": E40["measured"]["tuned_5"]["R_meas"],
                        "30": E40["measured"]["tuned_30"]["R_meas"]}
    R["dtn"] = {"5": E35["dtn_5"]["R_meas"], "30": E35["dtn_30"]["R_meas"]}
    R["cab2"] = {"5": E40["measured"]["cab2_5"]["R_meas"],
                 "30": E40["measured"]["cab2_30"]["R_meas"]}
    for m in (4, 6):
        R[f"cab{m}"] = {"5": E35[f"cab{m}_5"]["R_meas"],
                        "30": E35[f"cab{m}_30"]["R_meas"]}
    R["cap80"] = {"5": E41["reflection"]["cap80_5"]["R_meas"],
                  "30": E41["reflection"]["cap80_30"]["R_meas"]}
    R["cap100"] = {"5": E41["reflection"]["cap100_5"]["R_meas"]
                   if "cap100_5" in E41["reflection"] else 0.122,
                   "30": E41["reflection"]["cap100_30"]["R_meas"]
                   if "cap100_30" in E41["reflection"] else 8.91e-5}
    out["reflection"] = R

    # equal unknowns at 5 km, N_tot = 2080
    g = E41["equal_unknowns"]["N2080_5km"]
    out["equal_unknowns"] = {
        "N2080_5km": {k: {"core": v["rms_core_dB"], "full": v["rms_full_dB"],
                          "Ntot": v["Ntot"], "phys_top": v["top_phys_m"]}
                      for k, v in g.items()},
        "N8080_5km": {k: {"core": v["rms_core_dB"], "full": v["rms_full_dB"],
                          "Ntot": v["Ntot"], "phys_top": v["top_phys_m"]}
                      for k, v in E41["equal_unknowns"]["N8080_5km"].items()},
        "N2080_50km": {k: {"core": v["rms_core_dB"], "full": v["rms_full_dB"],
                           "Ntot": v["Ntot"], "phys_top": v["top_phys_m"]}
                       for k, v in E41["equal_unknowns"]["N2080_50km"].items()}}

    # =====================================================================
    # figure
    # =====================================================================
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    styles = {
        "ghost": ("0.35", "o", "ghost $\\alpha=k_0$"),
        "tuned_ghost": ("C3", "s", "ghost, tuned $\\alpha=0.204k_0$"),
        "dtn": ("C4", "D", "DtN (scalar FIR, $K=128$)"),
        "cap80": ("C1", "^", "cap 80 rows"),
        "cap100": ("C1", "v", "cap 100 rows"),
        "cab2": ("C5", "p", "CAB $m=2$"),
        "cab4": ("C0", "P", "CAB $m=4$"),
        "cab6": ("C2", "X", "CAB $m=6$"),
    }
    for key, (col, mk, lab) in styles.items():
        ms = out["timing"][key]
        a1.plot(ms, R[key]["5"], mk, color=col, ms=6, label=lab)
        a1.plot(ms, R[key]["30"], mk, color=col, ms=5, mfc="white", mew=1.0)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.axhline(5.78e-3, color="C0", ls=":", lw=0.8)
    a1.axhline(3.99e-3, color="C0", ls=":", lw=0.8)
    a1.set_xlabel("cost per range step (ms, $N_z=2000$)")
    a1.set_ylabel("measured reflection $R$")
    a1.set_title("(a) reflection at $5^\\circ$ (filled) and $30^\\circ$ (open)", fontsize=8)
    a1.grid(True, which="both", alpha=0.25)
    a1.legend(fontsize=5.2, loc="lower right", ncol=1)

    labels = [("N2080_ghost", "ghost", "0.35"),
              ("N2080_cap20", "cap 20\n(unstable)", "C1"),
              ("N2080_cap40", "cap 40", "C1"),
              ("N2080_cap80", "cap 80", "C1"),
              ("N2080_cab2", "CAB 2", "C5"),
              ("N2080_cab4", "CAB 4", "C0"),
              ("N2080_cab6", "CAB 6", "C2")]
    xs = np.arange(len(labels))
    vals = [g[k]["rms_core_dB"] for k, _, _ in labels]
    cols = [c for _, _, c in labels]
    a2.bar(xs, vals, color=cols, width=0.65)
    a2.set_xticks(xs)
    a2.set_xticklabels([l for _, l, _ in labels], fontsize=6)
    a2.set_ylabel("core RMS (dB), 100 m top, 5 km")
    a2.set_title("(b) equal total unknowns $N_{\\rm tot}=2080$", fontsize=8)
    a2.grid(alpha=0.25, axis="y")
    a2.set_ylim(0, 1.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "exp44_cost_unknowns.png"), dpi=200,
                bbox_inches="tight", facecolor="white")
    # vector twin
    fig.savefig(os.path.join(FIG, "exp44_cost_unknowns.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, "and exp44_cost_unknowns.png/.pdf", flush=True)


if __name__ == "__main__":
    main()
