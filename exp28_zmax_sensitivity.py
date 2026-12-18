# -*- coding: utf-8 -*-
"""exp28 -- domain-height sensitivity at 50 km, the engineering case.

The boundary is shown to matter only in shallow domains.  The engineering
question asked here is the one a link budget asks: for a range of 50 km, how
much does the predicted propagation loss depend on the arbitrary choice of the
computational top, and can the run be completed at all?

The shallow evaporation duct of Section VI-F (30 m, 50 ppm, antenna 10 m) is
run over 50 km, dx = 10 m, at

    Zmax = 60, 100, 150, 200, 400, 800 m

on an otherwise identical grid, with the first-order row (alpha = k0, canonical
assembly) and with the CAB m = 4.  Two grids are used:

  A. dz = 0.25 m (alpha*dz = 5.24): the coarse duct grid of the paper's 50 km
     three-dimensional case (Section VI-H).  Both closures are stable.
  B. dz = 0.05 m (alpha*dz = 1.05): the working grid of Section VI-F.  With
     the canonical assembly both closures complete the march at every Zmax.
  C. the alpha*dz scan at Zmax = 100 m: the first-order row at
     dz = 0.05, 0.1, 0.2, 0.25 and 0.5 m; all complete the march.  (The
     zeroed-coupling storage diverged at dz = 0.05 and 0.1 m; that is a
     banded-assembly defect, not a property of the row.  See exp31.)

Reported per (boundary, Zmax): core RMS against the converged tall-domain
reference (Zmax = 1600 m + 200-row cap; cross-checked against the
odd-extended SSFT at 800 m), the 50 km on-axis loss (z = 10 m), the 50 km
loss profile, the axis loss against range, and the power ratio.  The minimum
Zmax at which each boundary is within 0.1 dB of its converged value is
extracted, and the range shift at a given loss follows from the local loss
slope at 50 km.

Output: ``data/exp28_zmax_sensitivity.json``."""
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
from pecore.cab import PE2DCAB
from pecore.cap import PE2DStretched

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp28_zmax_sensitivity.json")

K0 = 2 * np.pi * 1e9 / 3e8
DX = 10.0
RMAX = 50e3
NSTEP = int(round(RMAX / DX))
Z_ANT, WAIST = 10.0, 8.0
DUCT_H, DUCT_S = 30.0, 50e-6
ZMAX_LIST = (60.0, 100.0, 150.0, 200.0, 400.0, 800.0)
NCAP_REF = 200
ZREF = 1600.0
AMP_DIV = 1e2                       # |u| above this counts as diverged

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB005 = np.array([complex(a, b) for a, b in
                   zip(next(r for r in DES if r["m"] == 4)["c_re"],
                       next(r for r in DES if r["m"] == 4)["c_im"])])
GRID = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]


def cab_for(dz):
    if abs(dz - 0.05) < 1e-12:
        return CAB005, next(r for r in DES if r["m"] == 4)
    r = next(r for r in GRID if r["m"] == 4 and abs(r["dz"] - dz) < 1e-12)
    return np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])]), r


out = {"config": {
    "f_Hz": 1e9, "k0": K0, "dx": DX, "range_m": RMAX,
    "duct_height_m": DUCT_H, "duct_strength_ppm": 50.0,
    "z_antenna_m": Z_ANT, "waist_m": WAIST,
    "Zmax_list": list(ZMAX_LIST),
    "reference": "tall domain Zmax = 1600 m + 200-row stretched cap",
    "reference_crosscheck": "odd-extended SSFT at Zmax = 800 m",
    "alpha_rule": "alpha = k0 (ghost row, corrected assembly)", "cab_m": 4,
    "nsteps": NSTEP, "mask": {"core_z_max_m": 40.0, "dB_floor": -40.0},
    "amp_diverged_threshold": AMP_DIV},
    "partA_coarse_dz0p25": {"reference": {}, "runs": {}, "convergence": {},
                            "range_shift": {}},
    "partB_resolved_dz0p05": {"reference": {}, "runs": {}, "convergence": {}},
    "partC_alpha_dz_scan": {},
    "wall_s": {}}


def core_mask(dref, z):
    return (z <= 40.0) & (dref > -40.0)


def make_launch(dz, zmax):
    nz = int(round(zmax / dz))
    z = np.arange(nz) * dz
    n2 = pc.evaporation_duct(z, DUCT_H, DUCT_S) ** 2
    u0 = pc.PE2D(K0, dz, nz, DX, n2=n2).initial_field(z, Z_ANT, WAIST)
    return z, n2, u0


def make_cond(dz, zmax, boundary):
    z, n2, u0 = make_launch(dz, zmax)
    if boundary == "cab":
        c, rec = cab_for(dz)
        return PE2DCAB(K0, dz, u0.size, DX, c, n2=n2), u0, rec
    return pc.PE2D(K0, dz, u0.size, DX, n2=n2, top="robin", alpha0=K0), u0, None


def march(mm, u0, dz, zmax):
    u = u0.copy()
    iax = int(round(Z_ANT / dz))
    axis = np.empty(NSTEP + 1)
    axis[0] = abs(u[iax])
    mx = [float(np.max(np.abs(u)))]
    div_x = None
    for k in range(NSTEP):
        u = mm.step(u)
        if not np.isfinite(u).all():
            div_x = (k + 1) * DX
            return None, axis, div_x, mx, (k + 1)
        a = abs(u[iax])
        axis[k + 1] = a
        if (k + 1) % 50 == 0:
            m = float(np.max(np.abs(u)))
            mx.append(m)
            if div_x is None and m > AMP_DIV:
                div_x = (k + 1) * DX
    return (None if div_x is not None else u), axis, div_x, mx, NSTEP


def converged_reference(dz):
    nzr = int(round(ZREF / dz))
    zr = np.arange(nzr) * dz
    n2r = pc.evaporation_duct(zr, DUCT_H, DUCT_S) ** 2
    m = PE2DStretched(K0, dz, nzr, DX, ncap=NCAP_REF, n2=n2r, atten_neper=12.0)
    u = m.initial_field(zr, Z_ANT, WAIST)
    peak = float(np.max(np.abs(u)))
    p0 = float(np.sum(np.abs(u) ** 2))
    iax = int(round(Z_ANT / dz))
    axis = np.empty(NSTEP + 1)
    axis[0] = abs(u[iax])
    for k in range(NSTEP):
        u = m.step(u)
        axis[k + 1] = abs(u[iax])
    uref = u[:int(round(800.0 / dz))].copy()
    return {"uref": uref, "peak": peak, "p0": p0, "n2": n2r,
            "loss_profile_50km": pc.to_db(uref, peak).tolist(),
            "axis_loss_vs_range": axis.tolist(),
            "loss_on_axis_50km_dB": float(20 * np.log10(
                abs(uref[iax]) / peak + 1e-30)),
            "power_ratio": float(np.sum(np.abs(u) ** 2) / p0)}


def run_part(tag, dz, zmax_list, boundary):
    t0 = time.time()
    ref = converged_reference(dz)
    z8 = np.arange(ref["uref"].size) * dz
    dref = pc.to_db(ref["uref"], ref["peak"])
    part = out[tag]
    part["runs"].setdefault(boundary, {})
    part["reference"] = {k: ref[k] for k in
                         ("loss_profile_50km", "loss_on_axis_50km_dB",
                          "power_ratio", "axis_loss_vs_range")}
    print(f"\n== {tag}: dz={dz:g}, reference tall {ZREF:g} m + "
          f"{NCAP_REF} rows: 50 km on-axis {ref['loss_on_axis_50km_dB']:.3f} dB, "
          f"power {ref['power_ratio']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # cross-check with the odd-extended SSFT at Zmax = 800 m
    nz8 = int(round(800.0 / dz))
    z88 = np.arange(nz8) * dz
    n28 = pc.evaporation_duct(z88, DUCT_H, DUCT_S) ** 2
    u08 = pc.PE2D(K0, dz, nz8, DX, n2=n28).initial_field(z88, Z_ANT, WAIST)
    ss = pc.SSFTDirichlet(K0, dz, nz8, DX, n2=n28, ntaper=200)
    us, _ = ss.run(u08, NSTEP)
    ds = pc.to_db(us, ref["peak"])
    dref8 = dref[:nz8]
    m8 = (z88 <= 40.0) & (dref8 > -40.0) & (ds > -40.0)
    part["reference"]["crosscheck_odd_ssft"] = {
        "rms_core_dB": float(np.sqrt(np.mean((ds[m8] - dref8[m8]) ** 2))),
        "loss_on_axis_50km_dB": float(20 * np.log10(
            abs(us[int(round(Z_ANT / dz))]) / ref["peak"] + 1e-30))}
    print(f"  cross-check odd SSFT at 800 m: core RMS "
          f"{part['reference']['crosscheck_odd_ssft']['rms_core_dB']:.3f} dB, "
          f"on-axis {part['reference']['crosscheck_odd_ssft']['loss_on_axis_50km_dB']:.3f} dB",
          flush=True)

    for zmax in zmax_list:
        mm, u0, car = make_cond(dz, zmax, boundary)
        nz = u0.size
        z = np.arange(nz) * dz
        t0 = time.time()
        u, axis, div_x, mx, done = march(mm, u0, dz, zmax)
        wall = time.time() - t0
        rec = {"Zmax_m": zmax, "Nz": nz, "wall_s": wall,
               "alpha_dz": float(K0 * dz),
               "cab_maxR_dB": (None if car is None else float(car["maxR_dB"])),
               "nsteps_done": int(done), "diverged": div_x is not None,
               "divergence_range_m": div_x,
               "max_abs_run": float(np.max(mx)) if mx else float("nan"),
               "stable": bool(u is not None),
               "axis_loss_vs_range": axis.tolist()}
        if u is not None:
            d = pc.to_db(u, ref["peak"])
            core = (z <= 40.0) & (dref[:nz] > -40.0) & (d > -40.0)
            rec.update({
                "rms_core_dB": float(np.sqrt(np.mean(
                    (d[core] - dref[:nz][core]) ** 2))),
                "mean_offset_core_dB": float(np.mean(d[core] - dref[:nz][core])),
                "n_core": int(core.sum()),
                "loss_on_axis_50km_dB": float(20 * np.log10(
                    abs(u[int(round(Z_ANT / dz))]) / ref["peak"] + 1e-30)),
                "loss_min_core_50km_dB": float(
                    np.min(d[:int(round(40.0 / dz))])),
                "loss_profile_50km": d.tolist(),
                "power_ratio": float(np.sum(np.abs(u) ** 2) / ref["p0"]),
                "max_abs_final": float(np.max(np.abs(u)))})
        part["runs"][boundary][f"{zmax:g}"] = rec
        print(f"  {boundary:5s} Zmax={zmax:6g}: "
              + (f"core RMS {rec['rms_core_dB']:.3f} dB, on-axis "
                 f"{rec['loss_on_axis_50km_dB']:7.3f} dB, power "
                 f"{rec['power_ratio']:.4f}" if u is not None
                 else f"DIVERGED at {div_x/1000.0:.2f} km, max|u| "
                      f"{rec['max_abs_run']:.2e}")
              + f" ({wall:.0f}s)", flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)

    # convergence of the stable boundary against its Zmax = 800 value
    if boundary in part["runs"]:
        runs = part["runs"][boundary]
        keys = [k for k in (f"{z:g}" for z in zmax_list) if k in runs
                and runs[k]["stable"]]
        if keys and f"{max(zmax_list):g}" in keys:
            for metric in ("rms_core_dB", "loss_on_axis_50km_dB"):
                vals = {k: runs[k][metric] for k in keys}
                conv = vals[f"{max(zmax_list):g}"]
                d = {k: abs(v - conv) for k, v in vals.items()}
                within = [float(k) for k in keys if d[k] <= 0.1]
                part["convergence"].setdefault(boundary, {})[metric] = {
                    "values": vals, "diff_from_max_dB": d,
                    "converged_value_dB": conv,
                    "min_Zmax_within_0p1_dB": (min(within) if within else None)}
                print(f"  {boundary:5s} {metric:24s} convergence: first within "
                      f"0.1 dB at Zmax = "
                      f"{min(within) if within else None}", flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def main():
    t00 = time.time()

    # ---------------- A. coarse grid, 50 km -----------------------------
    for boundary in ("ghost", "cab"):
        run_part("partA_coarse_dz0p25", 0.25, ZMAX_LIST, boundary)

    # ---------------- B. resolved grid, 50 km ---------------------------
    for boundary in ("ghost", "cab"):
        run_part("partB_resolved_dz0p05", 0.05, ZMAX_LIST, boundary)

    # ---------------- C. alpha*dz scan at Zmax = 100 m ------------------
    print("\n== part C: ghost row versus vertical step, Zmax = 100 m, 50 km ==",
          flush=True)
    for dz in (0.05, 0.1, 0.2, 0.25, 0.5):
        mm, u0, _ = make_cond(dz, 100.0, "ghost")
        t0 = time.time()
        u, axis, div_x, mx, done = march(mm, u0, dz, 100.0)
        rec = {"dz_m": dz, "alpha_dz": float(K0 * dz),
               "nsteps_done": int(done), "diverged": div_x is not None,
               "divergence_range_m": div_x,
               "max_abs_run": float(np.max(mx)) if mx else float("nan"),
               "axis_loss_vs_range": axis.tolist(),
               "max_abs_hist": mx,
               "wall_s": time.time() - t0}
        out["partC_alpha_dz_scan"][f"{dz:g}"] = rec
        print(f"  dz={dz:4g} (alpha dz={K0*dz:5.2f}): "
              + (f"diverged at {div_x/1000.0:.2f} km, max|u| {rec['max_abs_run']:.2e}"
                 if div_x is not None
                 else f"completed, max|u| {rec['max_abs_run']:.3f}")
              + f" ({rec['wall_s']:.0f}s)", flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)

    # range shift at a given loss, part A, both boundaries
    print("\n== range shift at fixed loss (part A) ==", flush=True)
    for boundary in ("ghost", "cab"):
        runs = out["partA_coarse_dz0p25"]["runs"][boundary]
        shifts = {}
        ref_ax = np.asarray(out["partA_coarse_dz0p25"]["reference"]
                            ["axis_loss_vs_range"])
        peak = 1.0
        x = np.arange(ref_ax.size) * DX / 1000.0
        ref_loss = 20 * np.log10(np.maximum(ref_ax, 1e-30))
        for zg in ("60", "100", "150", "200", "400"):
            ax = np.asarray(runs[zg]["axis_loss_vs_range"])
            loss = 20 * np.log10(np.maximum(ax, 1e-30))
            sel = (x >= 40.0) & (x <= 60.0)
            slope = float(np.polyfit(x[sel], loss[sel], 1)[0])
            dL = float(loss[-1] - ref_loss[-1])
            shifts[zg] = {"dL_50km_vs_reference_dB": dL,
                          "local_slope_dB_per_km": slope,
                          "range_shift_km": (float(dL / slope)
                                             if abs(slope) > 1e-6 else None)}
        out["partA_coarse_dz0p25"]["range_shift"][boundary] = shifts
        for k, v in shifts.items():
            print(f"  {boundary:5s} Zmax={k:>3s}m: dL "
                  f"{v['dL_50km_vs_reference_dB']:+.3f} dB, slope "
                  f"{v['local_slope_dB_per_km']:+.3f} dB/km, range shift "
                  f"{v['range_shift_km']:+.3f} km", flush=True)

    out["wall_s"]["total"] = time.time() - t00
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT} ({time.time()-t00:.0f}s)")

    # ---------------- figures -------------------------------------------
    zl = [f"{z:g}" for z in ZMAX_LIST]
    zz = np.array(ZMAX_LIST)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for boundary, col, lab in (("ghost", "C3", "ghost row ($\\alpha=k_0$)"),
                               ("cab", "C0", "CAB $m=4$")):
        runs = out["partA_coarse_dz0p25"]["runs"][boundary]
        ok = [k for k in zl if k in runs and runs[k]["stable"]]
        a1.semilogx([float(k) for k in ok], [runs[k]["rms_core_dB"] for k in ok],
                    "o-", color=col, ms=4, lw=1.1, label=lab)
        a2.semilogx([float(k) for k in ok],
                    [runs[k]["loss_on_axis_50km_dB"] for k in ok],
                    "o-", color=col, ms=4, lw=1.1, label=lab)
    a1.set_xlabel(r"$Z_{\max}$ (m)")
    a1.set_ylabel("core RMS vs converged (dB)")
    a1.set_xticks(zz); a1.set_xticklabels(zl, fontsize=6)
    a1.grid(alpha=0.25, which="both"); a1.legend(fontsize=6.5, loc="upper right")
    a1.set_title(r"(a) core error, $\Delta z=0.25$ m", fontsize=8)
    a2.set_xlabel(r"$Z_{\max}$ (m)")
    a2.set_ylabel("50 km on-axis loss (dB)")
    a2.set_xticks(zz); a2.set_xticklabels(zl, fontsize=6)
    a2.grid(alpha=0.25, which="both"); a2.legend(fontsize=6.5, loc="best")
    a2.set_title(r"(b) 50 km path loss, $\Delta z=0.25$ m", fontsize=8)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp28_zmax_sensitivity.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for boundary, col, lab in (("ghost", "C3", "ghost row"),
                               ("cab", "C0", "CAB $m=4$")):
        for zg, ls, alpha in (("100", "-", 1.0), ("200", "--", 0.8),
                              ("800", ":", 0.7)):
            runs = out["partB_resolved_dz0p05"]["runs"][boundary]
            if zg not in runs or not runs[zg]["stable"]:
                continue
            ax = np.asarray(runs[zg]["axis_loss_vs_range"])
            x = np.arange(ax.size) * DX / 1000.0
            a1.plot(x, 20 * np.log10(np.maximum(ax, 1e-30)), ls, color=col,
                    lw=0.9, alpha=alpha, label=f"{lab}, $Z_{{\\max}}$={zg} m")
    a1.set_xlabel("range (km)"); a1.set_ylabel("on-axis loss (dB)")
    a1.set_xlim(0, 50); a1.grid(alpha=0.25)
    a1.legend(fontsize=5.4, loc="lower left")
    a1.set_title(r"(a) resolved grid $\Delta z=0.05$ m", fontsize=8)
    for dz, ls in (("0.05", "-"), ("0.1", "--"), ("0.2", "-."),
                   ("0.25", ":"), ("0.5", (0, (1, 1)))):
        r = out["partC_alpha_dz_scan"].get(dz)
        if r is None:
            continue
        mx = np.asarray(r["max_abs_hist"])
        xm = (np.arange(mx.size)) * 50 * DX / 1000.0
        a2.semilogy(xm, np.maximum(mx, 1e-3), ls, lw=0.9,
                    label=rf"$\alpha\Delta z$={r['alpha_dz']:.2f}")
    a2.set_xlabel("range (km)"); a2.set_ylabel("max$|u|$")
    a2.set_xlim(0, 50); a2.grid(alpha=0.25, which="both")
    a2.legend(fontsize=5.4, loc="upper left")
    a2.set_title("(b) ghost row, $Z_{\\max}$=100 m", fontsize=8)
    fig.tight_layout(pad=0.4)
    p = os.path.join(FIG, "exp28_ghost_window.png")
    fig.savefig(p, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
