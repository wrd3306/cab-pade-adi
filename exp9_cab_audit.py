# -*- coding: utf-8 -*-
"""exp9 -- marching audit of the compact absorbing boundary (CAB).

What is measured
----------------
1. **Stability.**  max|u| versus range for a 1 GHz / 25 deg beam launched from
   z0 = 60 m towards the top (dz = 0.05 m, dx = 0.125 m, Zmax = 100 m); a
   long (100 000 step = 12.5 km) run with a random field concentrated *on* the
   boundary; and the 8000-step low-angle beam runs of the angle sweep.  A
   reactive or ill-posed boundary shows exponential growth here.
2. **Absorption.**  The beam is marched until its centre is 4 waist radii above
   Zmax; by then the incident energy has either left through the boundary or
   been reflected back into the domain.  The residual power fraction is
   ``p_res = sum|u|^2 / sum|u0|^2`` and, because the boundary absorbs whatever
   it transmits, ``R_meas = sqrt(p_res)`` is the energy reflection coefficient.
   At that range the reflected beam is at z ~ 60 m and has *not* reached the
   PEC bottom, so this is a single-reflection measurement.  (At 150 m the
   beam stops only three waists above the top and its residual still contains
   the tail of the incident beam; the 4-waist sweep is the converged
   measurement.  A range scan at 25 deg shows R_meas is constant from 193 m to
   500 m.)
3. **Cross-check of the algebraic design.**  ``R_meas`` is compared with
   ``R_rel = |P(z)/P(1/z)|`` at the same angle and with its Gaussian-spectrum
   average ``R_pred`` (the launch has waist 10 m, i.e. +-0.27 deg, which matters
   where R_rel has a sharp null).  The analytic Gaussian tail below Zmax at the
   measuring range is reported as the floor of the method.

The 20-row stretched cap (``PE2DStretched``, 12 neper) and the first-order
ghost row are marched through the identical setup; caps of 40 and 100 rows are
added to show that the 20-row results are a thickness limit, not a bug."""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import PE2DCAB, relation_reflection
from pecore.cap import PE2DStretched

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ
Z0 = 50.0
WAIST = 10.0
ANG = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
AMP_OK = 1e2          # |u| above this (launch peak = 1) counts as diverged

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in zip(r["c_re"], r["c_im"])])
       for r in DES}
RREL = {r["m"]: r["R_at_deg"] for r in DES}


def ncap_of(kind):
    if kind == "cap":
        return 20
    if kind.startswith("cap"):
        return int(kind[3:])
    return 0


def make(kind):
    """kind: 'ghost', 'cap', 'cap40', 'cap100', 'cab4', 'cab6'."""
    if kind == "ghost":
        return pc.PE2D(K0, DZ, NZ, DX, top="robin")
    nc = ncap_of(kind)
    if kind.startswith("cap"):
        return PE2DStretched(K0, DZ, NZ, DX, ncap=nc, atten_neper=12.0)
    return PE2DCAB(K0, DZ, NZ, DX, CAB[int(kind[3:])])


def launch(kind, theta_deg, z0=Z0, waist=WAIST):
    kz = K0 * np.sin(np.deg2rad(theta_deg))
    u = (np.exp(-((Z - z0) / waist) ** 2) * np.exp(1j * kz * Z)).astype(complex)
    nc = ncap_of(kind)
    if nc:
        u = np.concatenate([u, np.zeros(nc, dtype=complex)])
    return u


def run(kind, theta_deg, nst, record_every=0):
    m = make(kind)
    u = launch(kind, theta_deg)
    p0 = float(np.sum(np.abs(u[:NZ]) ** 2))
    mx, pw = [], []
    t0 = time.time()
    finite = True
    for k in range(nst + 1):
        if record_every and k % record_every == 0:
            mx.append(float(np.max(np.abs(u[:NZ]))))
            pw.append(float(np.sum(np.abs(u[:NZ]) ** 2) / p0))
        if k < nst:
            u = m.step(u)
            if not np.isfinite(u).all():
                finite = False
                mx.append(float("nan")); pw.append(float("nan"))
                break
    p_res = float(np.sum(np.abs(u[:NZ]) ** 2) / p0) if finite else float("nan")
    amax = float(np.max(np.abs(u[:NZ]))) if finite else float("nan")
    out = {"nsteps": nst, "range_m": nst * DX, "power_res": p_res,
           "absorbed_frac": (1.0 - p_res) if finite else float("nan"),
           "R_meas": float(np.sqrt(max(p_res, 0.0))) if finite else float("nan"),
           "maxamp": amax,
           "stable": bool(finite and amax < AMP_OK),
           "wall_s": time.time() - t0}
    if record_every:
        out["max_hist"] = mx
        out["power_hist"] = pw
        out["hist_every"] = record_every
    return out


def floor_frac(theta_deg, x_end, waist=WAIST):
    """Analytic Gaussian power below ZMAX when the centre is ZMAX+4*waist."""
    xR = K0 * waist ** 2 / 2.0
    w = waist * np.sqrt(1.0 + (x_end / xR) ** 2)
    zc = Z0 + x_end * np.tan(np.deg2rad(theta_deg))
    from math import erf, sqrt
    return float(0.5 * (erf(sqrt(2.0) * (ZMAX - zc) / w)
                        - erf(sqrt(2.0) * (0 - zc) / w)))


def predict_R(kind, theta_deg, waist=WAIST, npts=20001):
    """Beam-spectrum weighted algebraic reflection.

    The launched Gaussian has vertical wavenumber spectrum
    ``|A(k_z)|^2 ~ exp(-(k_z-k_z0)^2 waist^2/2)``; a homogeneous layer preserves
    it, so the reflected power fraction is the spectrum average of R_rel^2.
    """
    if not kind.startswith("cab"):
        return None
    c = CAB[int(kind[3:])]
    kz0 = K0 * np.sin(np.deg2rad(theta_deg))
    kz = np.linspace(kz0 - 5.0 / waist, kz0 + 5.0 / waist, npts)
    th = np.arcsin(np.clip(kz / K0, -1.0, 1.0))
    R = relation_reflection(c, K0 * np.sin(th) * DZ)
    wgt = np.exp(-(kz - kz0) ** 2 * waist ** 2 / 2.0)
    return float(np.sqrt(np.sum(R ** 2 * wgt) / np.sum(wgt)))


def nsteps_for(theta_deg, margin=4.0 * WAIST):
    x_end = (ZMAX + margin - Z0) / np.tan(np.deg2rad(theta_deg))
    return int(np.ceil(x_end / DX)), x_end


out = {"config": {"k0": K0, "dz": DZ, "dx": DX, "Zmax": ZMAX, "Nz": NZ,
                  "z0_beam": Z0, "waist": WAIST, "angles_deg": ANG,
                  "cap_rows": 20, "cap_atten_neper": 12.0, "amp_ok": AMP_OK},
       "design_file": "cab_design.json", "single_beam": {}, "angle_sweep": {},
       "cap_thickness": {}, "stability": {}, "duct": {}}

# ---------------------------------------------------------------- single beam
print("== single beam, theta=25 deg, range 150 m (the old exp9 setup) ==")
for kind in ("ghost", "cab4", "cab6", "cap"):
    r = run(kind, 25.0, int(150.0 / DX), record_every=200)
    out["single_beam"][kind] = r
    print(f"  {kind:5s}: end max|u|={r['maxamp']:.3e}  p_res={r['power_res']:.3e}"
          f"  R_meas={r['R_meas']:.3e}  stable={r['stable']}  ({r['wall_s']:.1f}s)")
    print(f"         max|u| history: {[f'{v:.2e}' for v in r['max_hist'][:9]]}")

# ---------------------------------------------------------------- angle sweep
print("\n== angle sweep (march until beam centre is 4 waists above Zmax) ==")
sweep = {k: {"theta": [], "R_meas": [], "R_rel": [], "R_pred": [], "power_res": [],
             "stable": [], "floor": []} for k in ("cab4", "cab6", "cap")}
for th in ANG:
    nst, x_end = nsteps_for(th)
    fl = floor_frac(th, x_end)
    print(f"  theta={th:4.1f} deg: {nst} steps ({x_end:.0f} m), floor={fl:.1e}")
    for kind in ("cab4", "cab6", "cap"):
        r = run(kind, th, nst)
        s = sweep[kind]
        s["theta"].append(th); s["R_meas"].append(r["R_meas"])
        s["R_rel"].append(float(RREL[int(kind[3:])][f"{th:.0f}"]) if kind.startswith("cab") else None)
        s["R_pred"].append(predict_R(kind, th))
        s["power_res"].append(r["power_res"]); s["stable"].append(r["stable"])
        s["floor"].append(fl)
        rr = s["R_rel"][-1]; rp = s["R_pred"][-1]
        ratio = r["R_meas"] / rp if rp else float("nan")
        print(f"     {kind:4s}: R_meas={r['R_meas']:.3e}  R_rel={rr if rr else float('nan'):.3e}"
              f"  R_pred={rp if rp else float('nan'):.3e}  meas/pred={ratio:5.3f}"
              f"  stable={r['stable']}")
out["angle_sweep"] = sweep

# ---------------------------------------------------------------- cap thickness
print("\n== cap thickness (same beam setup) ==")
for th in (5.0, 15.0, 30.0):
    nst, _ = nsteps_for(th)
    row = {}
    for kind in ("cap", "cap40", "cap100"):
        r = run(kind, th, nst)
        row[kind] = {"ncap": ncap_of(kind), "power_res": r["power_res"],
                     "R_meas": r["R_meas"], "stable": r["stable"]}
        print(f"  theta={th:4.1f} {kind:7s} ({ncap_of(kind):3d} rows):"
              f" R_meas={r['R_meas']:.3e}  stable={r['stable']}")
    out["cap_thickness"][f"{th:.0f}"] = row

# ---------------------------------------------------------------- stability
print("\n== long stability run (100 000 steps = 12 500 m), noise on the boundary ==")
rng = np.random.default_rng(3)
u0 = (rng.standard_normal(NZ) + 1j * rng.standard_normal(NZ))
u0 *= np.exp(-((Z - (ZMAX - 10.0)) / 10.0) ** 2) * 1e-3
u0[0] = 0.0
for kind in ("cab4", "cab6"):
    m = make(kind)
    u = u0.copy()
    mx = []
    nst = 100000
    for k in range(nst + 1):
        if k % 2000 == 0:
            mx.append(float(np.max(np.abs(u))))
        if k < nst:
            u = m.step(u)
            if not np.isfinite(u).all():
                mx.append(float("nan")); break
    mxarr = np.asarray(mx)
    if np.all(np.isfinite(mxarr[-20:])):
        rate = float(np.mean(np.diff(np.log(np.maximum(mxarr[-20:], 1e-300)))) / 2000.0)
    else:
        rate = float("nan")
    g = mxarr[-1] / mxarr[0] if np.isfinite(mxarr[-1]) else float("nan")
    out["stability"][kind] = {"nsteps": nst, "max_hist": mx, "growth": g,
                              "tail_growth_per_step": rate,
                              "stable": bool(np.isfinite(mxarr[-1]) and mxarr[-1] < AMP_OK)}
    print(f"  {kind}: max|u| {mxarr[0]:.2e} -> {mxarr[-1]:.2e}  growth={g:.3f}"
          f"  tail rate/step={rate:.2e}  stable={out['stability'][kind]['stable']}")

# ---------------------------------------------------------------- duct cases
print("\n== duct: evaporation duct 30 m / 50 ppm, 5 km, dz=0.05 ==")
DXd = 10.0
Rd = 5e3
for tag, Ztop in (("full_800m", 800.0), ("shallow_100m", 100.0)):
    Nzd = int(round(Ztop / DZ))
    Zd = np.arange(Nzd) * DZ
    n2d = pc.evaporation_duct(Zd, 30.0, 50e-6) ** 2
    u0d = pc.PE2D(K0, DZ, Nzd, DXd, n2=n2d).initial_field(Zd, 10.0, 8.0)
    peak = float(np.max(np.abs(u0d)))
    ss = pc.SSFTDirichlet(K0, DZ, Nzd, DXd, n2=n2d, ntaper=200)
    uref, _ = ss.run(u0d, int(Rd / DXd))
    dref = pc.to_db(uref, peak)
    core = (Zd <= 40.0) & (dref > -40.0)
    sec = {}
    for kind in ("robin", "adaptive"):
        m = pc.PE2D(K0, DZ, Nzd, DXd, n2=n2d, top=kind)
        u, _ = m.run(u0d, int(Rd / DXd), store=False)
        d = pc.to_db(u, peak)
        sec[kind] = {"rms_core_dB": float(np.sqrt(np.mean((d[core] - dref[core]) ** 2))),
                     "power_ratio": float(np.sum(np.abs(u) ** 2) / np.sum(np.abs(u0d) ** 2))}
    mc = PE2DCAB(K0, DZ, Nzd, DXd, CAB[4], n2=n2d)
    uc, _ = mc.run(u0d, int(Rd / DXd), store=False)
    dc = pc.to_db(uc, peak)
    sec["cab4"] = {"rms_core_dB": float(np.sqrt(np.mean((dc[core] - dref[core]) ** 2))),
                   "power_ratio": float(np.sum(np.abs(uc) ** 2) / np.sum(np.abs(u0d) ** 2))}
    sec["reference_power_ratio"] = float(np.sum(np.abs(uref) ** 2) / np.sum(np.abs(u0d) ** 2))
    # boundary-induced change relative to the ghost row, in the duct core
    base = None
    for kind in ("robin",):
        m = pc.PE2D(K0, DZ, Nzd, DXd, n2=n2d, top=kind)
        base, _ = m.run(u0d, int(Rd / DXd), store=False)
    db = pc.to_db(base, peak)
    sec["cab4"]["change_vs_robin_dB"] = float(np.sqrt(np.mean((dc[core] - db[core]) ** 2)))
    out["duct"][tag] = sec
    print(f"  {tag}: " + "  ".join(f"{k} RMS={v['rms_core_dB']:.2f}dB p={v['power_ratio']:.4f}"
                                   for k, v in sec.items() if k != "reference_power_ratio")
          + f"  ref p={sec['reference_power_ratio']:.4f}"
          + (f"  cab-vs-robin={sec['cab4']['change_vs_robin_dB']:.2f}dB" if "change_vs_robin_dB" in sec["cab4"] else ""))

with open(os.path.join(DAT, "exp9_cab_audit.json"), "w") as f:
    json.dump(out, f, indent=1)
print("\nwrote data/exp9_cab_audit.json")
