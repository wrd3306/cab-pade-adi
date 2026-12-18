# -*- coding: utf-8 -*-
"""exp18 -- three-dimensional terrain: does the compact boundary work over a
ridge?

The marchers carry an optional per-range surface height ``terrain_h`` (one
value per cross-range line).  The surface is imposed as a PEC (Dirichlet) row
in the vertical sweep at the nearest grid row and the field below it is
masked; the row is interior, so the m-band CAB row is untouched.

The experiment has four parts.

1. Flat equivalence: with ``terrain_h=None`` (and with a zero height field) the
   three marchers reproduce, bit for bit, the stored flat baseline
   (``flat_baseline.npz``).
2. Constant-height equivalence: a surface raised by a constant ``h0`` must
   reproduce the same march on a grid shortened by ``iz_h`` rows; the relative
   difference is machine precision.
3. An alternative terrain row (``pe3d_wide_pade.py``) is run on the same 2-D
   slice: it is a Leontovich ghost placed one column off the banded layout, so
   a constant raise does not reduce to the shifted flat march and the ridge run
   diverges.  This is reported, not used.
4. Production 3-D case at 1 GHz: an oblique Gaussian ridge
   h = h0 exp(-(u/Lx)^2) exp(-(v/Ly)^2), crest line at 25 deg to the
   cross-range axis, h0 = 150 m, Lx = 1 km, Ly = 200 m, range 12 km.  CAB m=4,
   a 20-row stretched cap and a tall domain (Zmax = 800 m, 200-row cap above
   the 800 m top) are compared on the same field.

All numbers quoted in Section VI-G are fields of
``data/exp18_3d_terrain.json``."""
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
sys.path.insert(0, os.path.join(HERE, "..", "code", "ijap_code_reproducibility"))
import pecore as pc
from pecore.cab3d import PE3DCAB
from pecore.cap3d import PE3DStretched

FIG = os.path.join(HERE, "figures")
DAT = os.path.join(HERE, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DAT, exist_ok=True)
OUT = os.path.join(DAT, "exp18_3d_terrain.json")

K0 = 2 * np.pi * 1e9 / 3e8

# ---- production 3-D grid -------------------------------------------------
NY, DY = 48, 5.0
DZ, ZMAX = 0.1, 400.0
NZ = int(round(ZMAX / DZ))
ZMAX_TALL = 800.0
NZ_TALL = int(round(ZMAX_TALL / DZ))
DX = 5.0
RMAX = 12000.0
NSTEP = int(round(RMAX / DX))
Z_ANT, WY, WZ, THETA = 30.0, 40.0, 25.0, 1.2
H0, X0, LX, LY = 150.0, 6000.0, 1000.0, 200.0
OBLIQUE_DEG = 25.0
S = np.tan(np.deg2rad(OBLIQUE_DEG))
NCAP = 20
REC = 200

Y = (np.arange(NY) - NY // 2) * DY
Z = np.arange(NZ) * DZ

DES = json.load(open(os.path.join(DAT, "cab_grid_scaling.json")))["designs"]
R4 = next(r for r in DES if r["m"] == 4 and abs(r["dz"] - DZ) < 1e-12)
CAB4 = np.array([complex(a, b) for a, b in zip(R4["c_re"], R4["c_im"])])

out = {
    "config": {
        "f_Hz": 1e9, "k0": K0, "Ny": NY, "dy": DY, "dz": DZ, "Zmax": ZMAX,
        "Nz": NZ, "dx": DX, "range_m": RMAX, "nsteps": NSTEP,
        "z_antenna_m": Z_ANT, "waist_y_m": WY, "waist_z_m": WZ,
        "elevation_deg": THETA, "alpha_dz": float(K0 * DZ),
        "terrain": {"h0_m": H0, "x0_m": X0, "Lx_m": LX, "Ly_m": LY,
                    "oblique_deg": OBLIQUE_DEG,
                    "formula": "h=h0*exp(-(d/Lx)^2-(y/Ly)^2), "
                               "d=x-x0-tan(oblique)*y"},
        "cab_m": 4, "cab_maxR_dB": float(R4["maxR_dB"]),
        "cap_rows": NCAP, "tall_Zmax_m": ZMAX_TALL,
        "tall_cap_rows": 200, "method": "PEC Dirichlet terrain row + masking",
    },
    "verification": {},
    "runs": {},
}


def dump():
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


def terrain_step(x):
    """Surface height (Ny,) at range ``x``."""
    d = x - X0 - S * Y
    return H0 * np.exp(-(d / LX) ** 2 - (Y / LY) ** 2)


# =========================================================================
# 1. flat equivalence against the pre-terrain code
# =========================================================================
print("verification: flat equivalence", flush=True)
B = np.load(os.path.join(DAT, "flat_baseline.npz"))
bK0 = float(B["k0"]); bNY = int(B["Ny"]); bDY = float(B["dy"])
bDZ = float(B["dz"]); bNZ = int(B["Nz"]); bDX = float(B["dx"])
bN = int(B["nsteps"])
bR4 = next(r for r in DES if r["m"] == 4 and abs(r["dz"] - bDZ) < 1e-12)
bCAB = np.array([complex(a, b) for a, b in zip(bR4["c_re"], bR4["c_im"])])

ver = out["verification"]
ver["flat_baseline"] = {}
for tag, mk, store, kwargs in (
        ("pe3d", lambda: pc.PE3D(bK0, bDY, bNY, bDZ, bNZ, bDX, top="robin"),
         "u_pe3d", {}),
        ("cab3d", lambda: PE3DCAB(bK0, bDY, bNY, bDZ, bNZ, bDX, bCAB),
         "u_cab3d", {}),
        ("cap3d", lambda: PE3DStretched(bK0, bDY, bNY, bDZ, bNZ, bDX, ncap=20),
         "u_cap3d", {})):
    for terr, nz in (("none", bNZ), ("zeros", bNZ)):
        m = mk()
        u = m.initial_field(30.0, 20.0, 10.0, theta_deg=10.0)
        for _ in range(bN):
            u = m.step(u, terrain_h=(None if terr == "none" else 0.0))
        ref = B[store]
        same = bool(np.array_equal(u, ref))
        ver["flat_baseline"][f"{tag}_{terr}"] = {
            "bit_equal": same,
            "max_abs_diff": float(np.max(np.abs(u - ref)))}
        print(f"  {tag:6s} terrain={terr:5s}: bit_equal={same}", flush=True)

# =========================================================================
# 2. constant-height equivalence: raise the surface, shorten the grid
# =========================================================================
print("verification: constant-height equivalence", flush=True)
ver["constant_height"] = {}
HC, NC, NSTEP_C, DXC = 5.0, 60, 60, 2.0
IZC = int(round(HC / DZ))
for tag, mk in (("pe3d", lambda nz: pc.PE3D(K0, DY, 5, DZ, nz, DXC, top="robin")),
                ("cab3d", lambda nz: PE3DCAB(K0, DY, 5, DZ, nz, DXC, bCAB))):
    mt = mk(400)
    ut = mt.initial_field(30.0, 10.0, 1e6)
    ut[:, :IZC + 1] = 0.0
    for _ in range(NSTEP_C):
        ut = mt.step(ut, terrain_h=HC)
    mf = mk(400 - IZC)
    uf = mf.initial_field(30.0 - HC, 10.0, 1e6)
    for _ in range(NSTEP_C):
        uf = mf.step(uf)
    rel = float(np.max(np.abs(ut[:, IZC + 1:] - uf[:, 1:]))
                / np.max(np.abs(uf)))
    ver["constant_height"][tag] = {"raise_m": HC, "rel_diff": rel}
    print(f"  {tag:6s}: constant raise vs shortened grid rel diff={rel:.2e}",
          flush=True)

# =========================================================================
# 3. original package terrain row on the same 2-D slice
# =========================================================================
print("verification: original package terrain row", flush=True)
try:
    from pe3d_wide_pade import PE3DWidePade
    NY2, DY2 = 5, 5.0
    DZ2, ZMAX2, DX2, RMAX2 = 0.1, 300.0, 2.0, 6000.0
    NZ2 = int(round(ZMAX2 / DZ2))
    NSTEP2 = int(round(RMAX2 / DX2))
    Z02, WZ2, WY2, TH2 = 30.0, 15.0, 1e6, 0.5
    H02, X02, LX2 = 150.0, 3000.0, 1000.0
    x2 = np.arange(NSTEP2 + 1) * DX2
    h2 = H02 * np.exp(-((x2 - X02) / LX2) ** 2)
    orig = {}
    # constant raise self-consistency of the reference row
    mt = PE3DWidePade(f=1e9, Ny=NY2, dy=DY2, Nz=400, dz=DZ2, dx=DXC,
                      R=NSTEP_C * DXC, z_ant=30.0, waist_y=WY2, waist_z=10.0)
    ut = mt.initial_field(); ut[:, :IZC] = 0.0
    prev = None
    for n in range(NSTEP_C):
        ut = mt.step(ut, terrain_h_y=HC, prev_h_y=prev); prev = HC
    mf = PE3DWidePade(f=1e9, Ny=NY2, dy=DY2, Nz=400 - IZC, dz=DZ2, dx=DXC,
                      R=NSTEP_C * DXC, z_ant=30.0 - HC, waist_y=WY2, waist_z=10.0)
    uf = mf.initial_field()
    for n in range(NSTEP_C):
        uf = mf.step(uf)
    orig["constant_raise"] = {
        "max_abs_u": float(np.max(np.abs(ut))),
        "rel_diff_vs_short_grid": float(
            np.max(np.abs(ut[:, IZC + 1:] - uf[:, 1:])) / np.max(np.abs(uf)))}
    # ridge run, stopped if it diverges
    m = PE3DWidePade(f=1e9, Ny=NY2, dy=DY2, Nz=NZ2, dz=DZ2, dx=DX2,
                     R=RMAX2, z_ant=Z02, waist_y=WY2, waist_z=WZ2,
                     theta_el_deg=TH2)
    u = m.initial_field(); prev = None
    mx = [float(np.max(np.abs(u)))]
    nstop = NSTEP2
    for n in range(NSTEP2):
        u = m.step(u, terrain_h_y=h2[n], prev_h_y=prev); prev = h2[n]
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1e6:
            nstop = n + 1
            break
        if (n + 1) % 100 == 0:
            mx.append(float(np.max(np.abs(u))))
    orig["ridge"] = {"diverged": bool(nstop < NSTEP2),
                     "steps_run": int(nstop), "max_abs_u": float(np.nanmax(mx)),
                     "final_max_abs_u": float(np.nanmax(np.abs(u)))}
    # same slice with the ported marcher (Dirichlet masking, no coordinate shift)
    mp = pc.PE3D(K0, DY2, NY2, DZ2, NZ2, DX2, top="robin")
    up = mp.initial_field(Z02, WY2, WZ2, theta_deg=TH2)
    p0 = float(np.sum(np.abs(up) ** 2))
    mxs = [float(np.max(np.abs(up)))]
    for n in range(NSTEP2):
        up = mp.step(up, terrain_h=h2[n])
        if (n + 1) % 100 == 0:
            mxs.append(float(np.max(np.abs(up))))
    orig["ridge"]["ported_final_max_abs_u"] = float(np.max(np.abs(up)))
    orig["ridge"]["ported_max_over_run"] = float(np.max(mxs))
    orig["ridge"]["ported_power_ratio"] = float(
        np.sum(np.abs(up) ** 2) / p0)
    if not orig["ridge"]["diverged"]:
        db_o = 10 * np.log10(np.abs(u[NY2 // 2]) ** 2 + 1e-30)
        db_p = 10 * np.log10(np.abs(up[NY2 // 2]) ** 2 + 1e-30)
        msk = db_p > db_p.max() - 40.0
        orig["ridge"]["rms_vs_ported_dB"] = float(np.sqrt(np.mean(
            (db_o[msk] - db_p[msk]) ** 2)))
    ver["original_package"] = orig
    print("  original package:", json.dumps(orig), flush=True)
except Exception as exc:                      # noqa: BLE001 - reported as data
    ver["original_package"] = {"error": repr(exc)}
    print("  original package check failed:", repr(exc), flush=True)

# ---- reference check: 2-D twin of the tall domain, two different absorbers
print("verification: tall-domain reference is absorber independent", flush=True)
NYR = 5
xr = np.arange(NSTEP + 1) * DX
hr = H0 * np.exp(-((xr - X0) / LX) ** 2)
ref_twin = {}
for tag, boundary, ncap in (("cab", "cab", 0), ("cap100", "cap", 100)):
    if boundary == "cab":
        m = PE3DCAB(K0, DY, NYR, DZ, NZ_TALL, DX, CAB4)
    else:
        m = PE3DStretched(K0, DY, NYR, DZ, NZ_TALL, DX, ncap=ncap)
    u = m.initial_field(Z_ANT, WY, WZ, theta_deg=THETA)
    t0 = time.time()
    for k in range(NSTEP):
        u = m.step(u, terrain_h=hr[k])
    pz = np.mean(np.abs(u[:, :NZ_TALL]) ** 2, axis=0)
    ref_twin[tag] = {"power_z": pz.tolist(), "wall_s": time.time() - t0}
    print(f"   2-D twin {tag}: {ref_twin[tag]['wall_s']:.0f}s", flush=True)
dbA = 10 * np.log10(np.asarray(ref_twin["cab"]["power_z"])
                    / max(np.asarray(ref_twin["cab"]["power_z"]).max(), 1e-300)
                    + 1e-30)
dbB = 10 * np.log10(np.asarray(ref_twin["cap100"]["power_z"])
                    / max(np.asarray(ref_twin["cab"]["power_z"]).max(), 1e-300)
                    + 1e-30)
mtwin = dbA > -40.0
ver["reference_check_2d_twin"] = {
    "Ny": NYR, "Zmax_m": ZMAX_TALL,
    "boundaries": ["CAB m=4", "100-row cap"],
    "rms_dB": float(np.sqrt(np.mean((dbB[mtwin] - dbA[mtwin]) ** 2))),
    "n_points": int(mtwin.sum()), "z_floor_dB": -40.0,
    "wall_s": {k: v["wall_s"] for k, v in ref_twin.items()},
}
print("  tall reference, two absorbers: RMS=%.3f dB over %d points"
      % (ver["reference_check_2d_twin"]["rms_dB"],
         ver["reference_check_2d_twin"]["n_points"]), flush=True)
dump()

# =========================================================================
# 4. production 3-D terrain runs
# =========================================================================
print("3-D terrain runs", flush=True)
launch = pc.PE3D(K0, DY, NY, DZ, NZ, DX, top="robin")
U0 = launch.initial_field(Z_ANT, WY, WZ, theta_deg=THETA)
P0 = float(np.sum(np.abs(U0) ** 2))
out["config"]["launch_power"] = P0


def run_case(tag, boundary, zmax=ZMAX, ncap=NCAP):
    nz = int(round(zmax / DZ))
    if boundary == "ghost":
        m = pc.PE3D(K0, DY, NY, DZ, nz, DX, top="robin")
    elif boundary == "cab":
        m = PE3DCAB(K0, DY, NY, DZ, nz, DX, CAB4)
    else:
        m = PE3DStretched(K0, DY, NY, DZ, nz, DX, ncap=ncap)
    u = U0.copy()
    if m.Nz > NZ:
        u = np.concatenate([u, np.zeros((NY, m.Nz - NZ), dtype=complex)], axis=1)
    hist = [float(np.max(np.abs(u[:, :NZ])))]
    t0 = time.time()
    for k in range(NSTEP):
        u = m.step(u, terrain_h=terrain_step((k + 1) * DX))
        if (k + 1) % REC == 0:
            hist.append(float(np.max(np.abs(u[:, :nz]))))
        if (k + 1) % (5 * REC) == 0:
            print(f"    {tag} {k+1}/{NSTEP} steps, {time.time()-t0:.0f}s",
                  flush=True)
    wall = time.time() - t0
    phys = np.mean(np.abs(u[:, :NZ]) ** 2, axis=0)
    pz_full = np.mean(np.abs(u) ** 2, axis=0)
    ratio = float(np.sum(np.abs(u[:, :NZ]) ** 2) / P0)
    ratio_full = float(np.sum(np.abs(u[:, :nz]) ** 2) / P0)
    rec = {"boundary": boundary, "Zmax_m": float(zmax), "Nz": int(nz),
           "ncap": int(ncap if boundary == "cap" else 0),
           "wall_s": wall, "power_ratio_0_400": ratio,
           "power_ratio_full": ratio_full,
           "max_abs_u_final": float(np.max(np.abs(u[:, :NZ]))),
           "max_abs_u_run": float(np.max(hist)),
           "stable": bool(np.isfinite(hist[-1]) and hist[-1] < 1e3),
           "hist": hist, "hist_every": REC * DX,
           "power_z_0_400": phys.tolist(),
           "power_z_full": pz_full.tolist()}
    out["runs"][tag] = rec
    dump()
    print(f"  {tag:8s} ({boundary:5s} Zmax={zmax:.0f}): power={ratio:.4f} "
          f"max|u|={rec['max_abs_u_final']:.3e} run_max={rec['max_abs_u_run']:.3e}"
          f"  {wall:.0f}s", flush=True)
    return rec


tall = run_case("tall", "cap", zmax=ZMAX_TALL, ncap=200)
cab = run_case("cab", "cab")
cap = run_case("cap20", "cap", ncap=20)
ghost = run_case("ghost", "ghost")

# ---- metrics against the tall-domain reference -------------------------
pref = np.asarray(tall["power_z_0_400"])
pref_full = np.asarray(tall["power_z_full"])
db_ref = 10 * np.log10(pref / pref.max() + 1e-30)
core = db_ref > -20.0
lee = (Z < H0) & (db_ref > -50.0) & (db_ref <= -5.0)
full = db_ref > -40.0
dbt = 10 * np.log10(pref_full / pref_full.max() + 1e-30)
masks = {"core": core, "lee": lee, "full": full}
out["masks"] = {k: {"n_points": int(v.sum()), "z_max_m": float(Z[v].max())
                    if np.any(v) else None} for k, v in masks.items()}
for tag in ("cab", "cap20", "ghost"):
    p = np.asarray(out["runs"][tag]["power_z_0_400"])
    db = 10 * np.log10(p / pref.max() + 1e-30)
    r = out["runs"][tag]
    for kname, mask in masks.items():
        r[f"rms_{kname}_dB"] = float(np.sqrt(np.mean((db[mask] - db_ref[mask]) ** 2)))
    r["mean_offset_core_dB"] = float(np.mean((db - db_ref)[core]))
    r["db_z_0_400"] = db.tolist()
tall["db_z_0_400"] = db_ref.tolist()
# reference self-consistency: the tall run profiled against itself
for kname in masks:
    tall[f"rms_{kname}_dB"] = 0.0
dump()
print("metrics:", flush=True)
for tag in ("tall", "cab", "cap20", "ghost"):
    r = out["runs"][tag]
    print(f"  {tag:6s}: core={r.get('rms_core_dB', 0):.3f} "
          f"lee={r.get('rms_lee_dB', 0):.3f} full={r.get('rms_full_dB', 0):.3f}"
          f" power={r['power_ratio_0_400']:.4f}", flush=True)

# =========================================================================
# figure: (a) terrain map, (b) loss against height at 12 km
# =========================================================================
import fig_exp18
fig_exp18.make_figure(out, os.path.join(FIG, "exp18_3d_terrain.png"))
print("wrote exp18_3d_terrain.json and exp18_3d_terrain.png", flush=True)
dump()
