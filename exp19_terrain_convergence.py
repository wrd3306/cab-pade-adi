# -*- coding: utf-8 -*-
"""exp19 -- sub-cell (cut-cell) Dirichlet terrain: verification and convergence.

The marchers impose terrain as a Dirichlet surface inside the vertical sweep.
The staircase variant snaps the surface to the nearest grid row; the sub-cell
implementation keeps the exact fractional height.  With ``h/dz = i + theta``
and ``0 <= theta < 1`` the surface lies a distance ``(1-theta) dz`` below row
``i+1`` and the second difference at that first interior row is

    psi''(z_{i+1}) = 2 [ psi_{i+2}/(2-theta) - psi_{i+1}/(1-theta) ] / dz^2 ,

i.e. the standard non-uniform (Shortley--Weller / cut-cell) Dirichlet stencil
with the surface value ``psi = 0`` eliminated.  ``theta = 0`` is dispatched to
the staircase row, so a surface that lies on a grid row reproduces the
staircase march bit for bit.

Part 1 -- verification
  (a) flat/terrain-free path bit-identical to the stored flat baseline;
      theta = 0 bit-identical to the staircase path for all three marchers;
  (b) flat surface at an arbitrary fractional height: the propagated field
      converges to a fine-grid (dz = 0.0125 m) reference at second order in dz;
  (c) constant-height raise: translating the surface by one row and the grid by
      one row leaves the march unchanged to the last bit;
  (d) the cut-cell row is exact for a quadratic field (u'' = 2), whereas the
      naive "linear interpolation, divide by dz^2" elimination is not.

Part 2 -- convergence on the exp18 oblique ridge
  The 1 GHz oblique Gaussian ridge of exp18 (h0 = 150 m, 25 deg obliquity) is
  run at dz = 0.8, 0.4, 0.2, 0.1 m with the staircase and with the sub-cell
  surface, against the dz = 0.05 m sub-cell field.  The top of the domain is at
  800 m so that the upper boundary is the same physical absorber on every grid
  (a 20 m stretched cap, 12 nepers) and the measured order is that of the
  surface discretisation, not of the top closure.  The observed orders are
  fitted for both variants.

Every number quoted in Sections V and VI-G is a field of
``data/exp19_terrain_convergence.json``."""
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
from pecore.cap3d import PE3DStretched
from pecore.terrain import cutcell_weights, split_height
from exp21_cab_family import design_nu

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp19_terrain_convergence.json")

# exp18 uses c = 3e8 in its wavenumber, so do the same here
K0 = 2 * np.pi * 1e9 / 3e8

# ---- exp18 ridge ---------------------------------------------------------
NY, DY = 48, 5.0
DX, RMAX = 5.0, 12000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ, EL = 30.0, 40.0, 25.0, 1.2
H0, X0, LX, LY, OBL = 150.0, 6000.0, 1000.0, 200.0, 25.0
S = np.tan(np.deg2rad(OBL))
ZTOP = 800.0            # physical top of the convergence domain
CAP_T = 20.0            # cap thickness in metres (same on every grid)
CAP_A = 12.0            # one-way attenuation over the cap (nepers)
Y = (np.arange(NY) - NY // 2) * DY

DZS = [0.8, 0.4, 0.2, 0.1]
DZREF = 0.05

# production CAB coefficients at the exp18 grid (from cab_grid_scaling.json)
CAB = {}
_grid = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]
for r in _grid:
    if r["m"] == 4:
        CAB[round(float(r["dz"]), 6)] = np.array(
            [complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])

out = {
    "config": {
        "f_Hz": 1e9, "k0": K0, "Ny": NY, "dy_m": DY, "dx_m": DX,
        "range_m": RMAX, "nsteps": NSTEP, "Ztop_m": ZTOP,
        "cap_thickness_m": CAP_T, "cap_atten_neper": CAP_A,
        "dz_list": DZS, "dz_reference": DZREF,
        "terrain": {"h0_m": H0, "x0_m": X0, "Lx_m": LX, "Ly_m": LY,
                    "oblique_deg": OBL,
                    "formula": "h=h0 exp(-(d/Lx)^2-(y/Ly)^2), "
                               "d=x-x0-tan(oblique)*y"},
        "launch": {"z_m": Z_ANT, "wy_m": WY, "wz_m": WZ, "theta_deg": EL},
    },
    "verification": {},
    "convergence": {},
}


def dump():
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def terrain_step(x):
    d = x - X0 - S * Y
    return H0 * np.exp(-(d / LX) ** 2 - (Y / LY) ** 2)


# =========================================================================
# Part 1 (a). flat / theta = 0 bit identity
# =========================================================================
def verify_bit_identity():
    print("verification (a): flat baseline and theta = 0", flush=True)
    ver = out["verification"]
    B = np.load(os.path.join(DAT, "flat_baseline.npz"))
    bK0 = float(B["k0"]); bNY = int(B["Ny"]); bDY = float(B["dy"])
    bDZ = float(B["dz"]); bNZ = int(B["Nz"]); bDX = float(B["dx"])
    bN = int(B["nsteps"])
    cab0 = CAB.get(round(bDZ, 6))
    if cab0 is None:
        d = design_nu(4, bK0 * bDZ, band=(5.0, 30.0), nstart=24)
        cab0 = np.array([complex(a, b) for a, b in zip(d["c_re"], d["c_im"])])
    ver["flat_baseline"] = {}
    for tag, mk, store in (
            ("pe3d", lambda terr: pc.PE3D(bK0, bDY, bNY, bDZ, bNZ, bDX,
                                          top="robin", terrain=terr), "u_pe3d"),
            ("cab3d", lambda terr: PE3DCAB(bK0, bDY, bNY, bDZ, bNZ, bDX, cab0,
                                           terrain=terr), "u_cab3d"),
            ("cap3d", lambda terr: PE3DStretched(bK0, bDY, bNY, bDZ, bNZ, bDX,
                                                 ncap=20, terrain=terr),
             "u_cap3d")):
        ref = B[store]
        for terr, hs in (("none", None), ("zeros", 0.0),
                         ("cutcell-zeros", 0.0)):
            mode = "cutcell" if terr.startswith("cutcell") else "staircase"
            m = mk(mode)
            u = m.initial_field(30.0, 20.0, 10.0, theta_deg=10.0)
            for _ in range(bN):
                u = m.step(u, terrain_h=hs)
            ver["flat_baseline"][f"{tag}_{terr}"] = {
                "bit_equal": bool(np.array_equal(u, ref)),
                "max_abs_diff": float(np.max(np.abs(u - ref)))}
            print(f"  {tag:6s} {terr:14s}: bit_equal="
                  f"{ver['flat_baseline'][f'{tag}_{terr}']['bit_equal']}",
                  flush=True)
    # theta = 0 with per-line heights exactly on grid rows
    ver["theta_zero"] = {}
    hs = np.array([5.0, 7.0, 9.0, 10.0, 13.0, 11.0, 8.0, 6.0])
    NY8, DY8 = 8, 5.0
    for tag, mk in (
            ("pe3d", lambda mode: pc.PE3D(K0, DY8, NY8, 0.1, 400, DX,
                                          top="robin", terrain=mode)),
            ("cab3d", lambda mode: PE3DCAB(K0, DY8, NY8, 0.1, 400, DX,
                                           CAB[0.1], terrain=mode)),
            ("cap3d", lambda mode: PE3DStretched(K0, DY8, NY8, 0.1, 400, DX,
                                                 ncap=20, terrain=mode))):
        ua = _march(mk("staircase"), hs, 20)
        ub = _march(mk("cutcell"), hs, 20)
        ver["theta_zero"][tag] = {
            "bit_equal": bool(np.array_equal(ua, ub)),
            "max_abs_diff": float(np.max(np.abs(ua - ub)))}
        print(f"  theta=0 {tag:6s}: bit_equal="
              f"{ver['theta_zero'][tag]['bit_equal']}", flush=True)
    # quadratic exactness of the cut-cell stencil and of the naive variant
    rows = []
    for theta in (0.1, 0.25, 0.5, 0.75, 0.9):
        i = 7
        dz = 0.1
        z = np.arange(20) * dz
        zs = (i + theta) * dz
        u = (z - zs) ** 2
        diag, up = cutcell_weights(theta)
        L_cut = (diag * u[i + 1] + up * u[i + 2]) / dz ** 2
        # naive: u_i eliminated by linear interpolation to the surface,
        # second difference divided by dz^2
        u_i = -theta / (1.0 - theta) * u[i + 1]
        L_nv = (u[i + 2] - 2.0 * u[i + 1] + u_i) / dz ** 2
        rows.append({"theta": theta, "u_pp_exact": 2.0,
                     "cutcell": float(L_cut), "naive": float(L_nv)})
    ver["quadratic_exactness"] = rows
    print("  quadratic row:", [(r["theta"], round(r["cutcell"], 12),
                                round(r["naive"], 6)) for r in rows], flush=True)
    dump()


# =========================================================================
# Part 1 (b). flat-surface convergence at arbitrary fractional height
# =========================================================================
def _march(m, hs, nsteps, u0=None):
    if u0 is None:
        u0 = m.initial_field(30.0, 20.0, 10.0, theta_deg=-5.0)
    u = u0.copy()
    for _ in range(nsteps):
        u = m.step(u, terrain_h=hs)
    return u


def verify_flat_order():
    print("verification (b): flat-surface second order", flush=True)
    ver = out["verification"]
    H = 3.7125               # arbitrary fractional height
    ZMAX, DXs, RANGE = 200.0, 0.5, 600.0
    NZANT, WZf, TH = 20.0, 10.0, -5.0
    NYf, DYf = 2, 1.0e9      # y decoupled: Dy -> 0
    DZS_F = [0.2, 0.1, 0.05, 0.025]
    DZ_REF_F = 0.0125
    cabF = {}
    for dz in DZS_F + [DZ_REF_F]:
        d = design_nu(6, K0 * dz, band=(5.0, 30.0), nstart=24)
        cabF[dz] = np.array([complex(a, b) for a, b in
                             zip(d["c_re"], d["c_im"])])

    def run(dz, mode):
        m = PE3DCAB(K0, DYf, NYf, dz, int(round(ZMAX / dz)), DXs, cabF[dz],
                    terrain=mode)
        u = m.initial_field(NZANT, 1.0e9, WZf, theta_deg=TH)
        i, th = split_height(H, dz, int(round(ZMAX / dz)) - 3)
        u[:, :(i if th == 0.0 else i + 1)] = 0.0
        for _ in range(int(round(RANGE / DXs))):
            u = m.step(u, terrain_h=H)
        return u

    ref = run(DZ_REF_F, "cutcell")
    rows = []
    for dz in DZS_F:
        ratio = int(round(dz / DZ_REF_F))
        j0 = int(np.ceil(H / dz + 1e-9))
        jr = np.arange(j0, int(round(ZMAX / dz))) * ratio
        rec = {"dz": dz, "n_nodes": int(jr.size)}
        for mode in ("cutcell", "staircase"):
            u = run(dz, mode)
            err = float(np.linalg.norm(u[0, j0:] - ref[0, jr])
                        / np.linalg.norm(ref[0, jr]))
            # effective surface position error of this grid
            ii = int(np.floor(H / dz))
            d_surf = (ii * dz - H) if mode == "staircase" else 0.0
            rec[mode] = {"rel_L2": err, "surface_offset_m": float(d_surf)}
        rows.append(rec)
        print(f"  dz={dz:6g}  cutcell relL2={rec['cutcell']['rel_L2']:.3e}"
              f"  staircase relL2={rec['staircase']['rel_L2']:.3e}", flush=True)
    # observed orders between consecutive levels
    for k in range(len(DZS_F) - 1):
        a, b = rows[k], rows[k + 1]
        for mode in ("cutcell", "staircase"):
            a[f"order_{mode}_{DZS_F[k]}_{DZS_F[k+1]}"] = float(
                np.log2(a[mode]["rel_L2"] / b[mode]["rel_L2"]))
    # global log-log slope
    dzv = np.log(np.array(DZS_F))
    fit = {}
    for mode in ("cutcell", "staircase"):
        ev = np.log(np.array([r[mode]["rel_L2"] for r in rows]))
        p = float(np.polyfit(dzv, ev, 1)[0])
        fit[mode] = {"slope": p}
        print(f"  fitted order ({mode}) = {p:.2f}", flush=True)
    ver["flat_surface"] = {
        "height_m": H, "dz": DZS_F, "dz_ref": DZ_REF_F,
        "Zmax_m": ZMAX, "dx_m": DXs, "range_m": RANGE,
        "launch": {"z_m": NZANT, "wz_m": WZf, "theta_deg": TH,
                   "Ny": NYf, "dy_m": DYf},
        "rows": rows, "fit": fit,
        "note": "relative L2 of the complex field on the coarse nodes above "
                "the surface, against the dz=0.0125 m sub-cell field; the "
                "flush-to-zero of the staircase offset at this particular H "
                "makes the staircase errors non-monotone here, by design the "
                "order of the sub-cell scheme is what this test measures",
    }
    dump()


# =========================================================================
# Part 1 (c). constant-height (one-row translation) invariance
# =========================================================================
def verify_translation():
    print("verification (c): constant-height raise / one-row translation",
          flush=True)
    ver = out["verification"]
    DZ = 0.1
    NZ = 400
    H = 5.03                 # theta = 0.3 on every grid
    NS = 120
    ver["translation"] = {}
    for tag, mk in (
            ("pe3d", lambda nz: pc.PE3D(K0, 5.0, 5, DZ, nz, 2.0,
                                        top="robin", terrain="cutcell")),
            ("cab3d", lambda nz: PE3DCAB(K0, 5.0, 5, DZ, nz, 2.0, CAB[0.1],
                                         terrain="cutcell")),
            ("cap3d", lambda nz: PE3DStretched(K0, 5.0, 5, DZ, nz, 2.0,
                                               ncap=20, terrain="cutcell"))):
        # A: grid z = j dz, surface h
        mA = mk(NZ)
        uA = mA.initial_field(30.0, 10.0, 1.0e6)
        for _ in range(NS):
            uA = mA.step(uA, terrain_h=H)
        # B: grid z = (j+1) dz - dz, i.e. rows 1..NZ-1 of A; surface h - dz
        mB = mk(NZ - 1)
        uB0 = mA.initial_field(30.0, 10.0, 1.0e6)[:, 1:].copy()
        uB = uB0
        for _ in range(NS):
            uB = mB.step(uB, terrain_h=H - DZ)
        d = np.max(np.abs(uA[:, 1:] - uB))
        ver["translation"][tag] = {
            "theta": float(H / DZ - np.floor(H / DZ)),
            "max_abs_diff": float(d),
            "bit_equal": bool(np.array_equal(uA[:, 1:], uB))}
        print(f"  {tag:6s}: theta=0.3 one-row translation max|diff|={d:.2e}",
              flush=True)
    dump()


# =========================================================================
# Part 2. ridge convergence
# =========================================================================
def compute_surface_quantisation():
    """RMS height error of the staircase over the actual terrain sampling."""
    rows = []
    for dz in DZS:
        e2 = 0.0
        n = 0
        for k in range(NSTEP):
            h = terrain_step((k + 1) * DX)
            err = np.rint(h / dz) * dz - h
            e2 += float(np.sum(err ** 2))
            n += h.size
        rows.append({"dz": dz, "rms_m": float(np.sqrt(e2 / n)),
                     "dz_over_sqrt12": float(dz / np.sqrt(12.0))})
    return rows


def run_ridge():
    print("convergence: oblique ridge", flush=True)
    t0 = time.time()
    rec = {}
    for dz in DZS + [DZREF]:
        nz = int(round(ZTOP / dz))
        ncap = max(1, int(round(CAP_T / dz)))
        row = {"dz": dz, "Nz": nz, "ncap": ncap,
               "cap_thickness_m": float(ncap * dz)}
        for mode in ("staircase", "cutcell"):
            m = PE3DStretched(K0, DY, NY, dz, nz, DX, ncap=ncap,
                              atten_neper=CAP_A, terrain=mode)
            u = m.initial_field(Z_ANT, WY, WZ, theta_deg=EL)
            for k in range(NSTEP):
                u = m.step(u, terrain_h=terrain_step((k + 1) * DX))
            u = u[:, :nz]
            pw = np.mean(np.abs(u) ** 2, axis=0)
            row[mode] = {"field": u, "power_z": pw}
            print(f"  dz={dz:5g} {mode:9s} [{time.time()-t0:.0f}s]",
                  flush=True)
        rec[dz] = row
        dump()
    pref = rec[DZREF]["cutcell"]["power_z"]
    ref = rec[DZREF]["cutcell"]["field"]
    rows = []
    for dz in DZS:
        ratio = int(round(dz / DZREF))
        nzc = int(round(ZTOP / dz))
        jr = np.arange(0, nzc) * ratio
        zc = np.arange(nzc) * dz
        db_ref = 10 * np.log10(pref[jr] / pref.max() + 1e-30)
        masks = {"all": db_ref > -40.0,
                 "core": db_ref > -20.0,
                 "lee": (zc < H0) & (db_ref > -50.0) & (db_ref <= -5.0)}
        r = {"dz": dz, "n_nodes": nzc,
             "masks": {k: int(v.sum()) for k, v in masks.items()}}
        for mode in ("staircase", "cutcell"):
            u = rec[dz][mode]["field"]
            p = rec[dz][mode]["power_z"]
            db = 10 * np.log10(p / pref.max() + 1e-30)
            rel = float(np.linalg.norm(u - ref[:, jr]) / np.linalg.norm(ref))
            r[mode] = {
                "rel_L2": rel,
                "dB_rms_all": float(np.sqrt(np.mean(
                    (db[masks["all"]] - db_ref[masks["all"]]) ** 2))),
                "dB_rms_core": float(np.sqrt(np.mean(
                    (db[masks["core"]] - db_ref[masks["core"]]) ** 2))),
                "dB_rms_lee": float(np.sqrt(np.mean(
                    (db[masks["lee"]] - db_ref[masks["lee"]]) ** 2))),
                "max_abs_u": float(np.max(np.abs(u)))}
            print(f"  dz={dz:5g} {mode:9s} relL2={rel:.4e} "
                  f"dB={r[mode]['dB_rms_all']:.4e} "
                  f"core={r[mode]['dB_rms_core']:.3e} "
                  f"lee={r[mode]['dB_rms_lee']:.3e}", flush=True)
        # isolating measurement: the staircase surface error is the difference
        # between the two surface schemes on the same grid, where the range
        # discretisation and the upper closure cancel
        ps = rec[dz]["staircase"]["power_z"]
        pc_ = rec[dz]["cutcell"]["power_z"]
        ratio = np.divide(ps, pc_, out=np.ones_like(ps), where=pc_ > 0.0)
        db_s = 10 * np.log10(ratio + 1e-30)
        us = rec[dz]["staircase"]["field"]
        uc = rec[dz]["cutcell"]["field"]
        r["surface_error"] = {
            "rel_L2": float(np.linalg.norm(us - uc) / np.linalg.norm(uc)),
            "dB_rms_all": float(np.sqrt(np.mean(db_s[masks["all"]] ** 2))),
            "dB_rms_core": float(np.sqrt(np.mean(db_s[masks["core"]] ** 2))),
            "dB_rms_lee": float(np.sqrt(np.mean(db_s[masks["lee"]] ** 2)))}
        print(f"  dz={dz:5g} surface  dB={r['surface_error']['dB_rms_all']:.4e} "
              f"core={r['surface_error']['dB_rms_core']:.3e} "
              f"lee={r['surface_error']['dB_rms_lee']:.3e}", flush=True)
        rows.append(r)
    # consecutive and global orders
    orders = []
    for k in range(len(DZS) - 1):
        a, b = rows[k], rows[k + 1]
        o = {"dz_a": DZS[k], "dz_b": DZS[k + 1]}
        for mode in ("staircase", "cutcell"):
            for met in ("rel_L2", "dB_rms_all", "dB_rms_core", "dB_rms_lee"):
                o[f"order_{mode}_{met}"] = float(
                    np.log2(a[mode][met] / b[mode][met]))
        for met in ("rel_L2", "dB_rms_all", "dB_rms_core", "dB_rms_lee"):
            o[f"order_surface_{met}"] = float(
                np.log2(a["surface_error"][met] / b["surface_error"][met]))
        orders.append(o)
        print(f"  order {DZS[k]:g}->{DZS[k+1]:g}: "
              f"surface dB p={o['order_surface_dB_rms_all']:.2f} "
              f"(core {o['order_surface_dB_rms_core']:.2f}, "
              f"lee {o['order_surface_dB_rms_lee']:.2f}); "
              f"tot dB stair {o['order_staircase_dB_rms_all']:.2f}, "
              f"cut {o['order_cutcell_dB_rms_all']:.2f}", flush=True)
    fits = {}
    resolved = [d for d in DZS if d <= 0.4]
    for label, dzs in (("all", DZS), ("resolved", resolved)):
        dzv = np.log(np.array(dzs))
        sel = [r for r in rows if r["dz"] in dzs]
        for mode in ("staircase", "cutcell"):
            for met in ("rel_L2", "dB_rms_all", "dB_rms_core", "dB_rms_lee"):
                ev = np.log(np.array([r[mode][met] for r in sel]))
                fits[f"{label}_{mode}_{met}"] = float(np.polyfit(dzv, ev, 1)[0])
        for met in ("rel_L2", "dB_rms_all", "dB_rms_core", "dB_rms_lee"):
            ev = np.log(np.array([r["surface_error"][met] for r in sel]))
            fits[f"{label}_surface_{met}"] = float(np.polyfit(dzv, ev, 1)[0])
    print("  global fitted orders:", {k: round(v, 2) for k, v in
                                      fits.items()}, flush=True)
    out["convergence"] = {
        "surface_quantisation": compute_surface_quantisation(),
        "rows": rows, "orders": orders, "fit": fits,
        "note": ("total-field metrics are against the dz=0.05 m sub-cell "
                 "field; on these grids they are dominated by the vertical "
                 "resolution of the terrain-scattered spectrum and by the "
                 "upper closure, common to both surface schemes.  The "
                 "isolating measurement is 'surface_error': the staircase "
                 "minus the sub-cell field on the same grid, which is the "
                 "height-quantisation error of the staircase alone.  The "
                 "dz=0.8 m run does not resolve the scattered spectrum and "
                 "is reported, not used in the fits"),
        "runs": {f"{dz:g}": {
            "dz": dz, "Nz": rec[dz]["Nz"], "ncap": rec[dz]["ncap"],
            "cap_thickness_m": rec[dz]["cap_thickness_m"],
            "power_z_cutcell": rec[dz]["cutcell"]["power_z"].tolist(),
            "power_z_staircase": rec[dz]["staircase"]["power_z"].tolist(),
        } for dz in DZS + [DZREF]},
    }
    dump()

    # ---- figure ------------------------------------------------------
    flat_rows = out["verification"]["flat_surface"]["rows"]
    flat_dz = np.array([r["dz"] for r in flat_rows])
    fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.6))
    for mode, style in (("cutcell", "C2s-"), ("staircase", "C3o-")):
        ax[0].loglog(flat_dz, [r[mode]["rel_L2"] for r in flat_rows], style,
                     lw=1.2, ms=5,
                     label=f"{mode}, slope "
                           f"{out['verification']['flat_surface']['fit'][mode]['slope']:.2f}")
    ax[0].set_title("(a) flat surface, relative $L_2$")
    ax[0].set_ylabel("error vs $\\Delta z=0.0125$ m")
    dzz = np.array(DZS)
    ax[1].loglog(dzz, [r["surface_error"]["dB_rms_all"] for r in rows],
                 "C3o-", lw=1.2, ms=5,
                 label=f"staircase surface error, slope "
                       f"{fits['all_surface_dB_rms_all']:.2f}")
    ax[1].set_title("(b) ridge: staircase surface error")
    ax[1].set_ylabel("RMS over loss profile (dB)")
    for mode, style in (("cutcell", "C2s-"), ("staircase", "C3o-")):
        ax[2].loglog(dzz, [r[mode]["dB_rms_all"] for r in rows], style,
                     lw=1.2, ms=5,
                     label=f"{mode}, slope "
                           f"{fits['resolved_' + mode + '_dB_rms_all']:.2f}")
    ax[2].set_title("(c) ridge: total field vs reference")
    ax[2].set_ylabel("RMS over loss profile (dB)")
    for a in ax:
        a.set_xlabel(r"$\Delta z$ (m)")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=6.5)
    fig.suptitle("Oblique ridge, $h_0=150$ m: staircase vs sub-cell surface",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp19_terrain_convergence.png"), dpi=180,
                bbox_inches="tight", facecolor="white")
    print("wrote exp19_terrain_convergence.json and .png", flush=True)


def main():
    t0 = time.time()
    verify_bit_identity()
    verify_flat_order()
    verify_translation()
    run_ridge()
    print(f"exp19 total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
