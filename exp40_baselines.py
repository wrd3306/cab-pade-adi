# -*- coding: utf-8 -*-
"""exp40 -- fair one-coefficient baselines, the first-order zero positions and
the definition of the "one per cent" agreement.

Baselines, zero positions and the definition of the agreement.

  * zero of the first-order row: R=0  <=>  sin(kz dz) = alpha dz, hence
    sin(theta) = arcsin(alpha dz)/(k0 dz); for alpha=k0 this ratio is >1 for
    every dz>0, so there is no physical upgoing perfect-absorption angle.
    Positions at k0 dz = 0.5, 1.0, 1.0472 are tabulated.
  * baselines on the same band 5-30 deg and the same minimax objective:
      - ghost row, alpha = k0 (the standard choice, worst single point);
      - ghost row with the optimal real alpha (equal ripple at the band edges);
      - ghost row with a complex alpha, minimax over (Re alpha, Im alpha);
      - single-pole Schur row psi_{N+1} + c1 psi_N = 0, |root|<1, one complex
        coefficient, minimax;
      - CAB m=2..6.
  * measured reflection of the tuned ghost row and of the m=2 CAB design on
    the same 10 m-waist beam as exp9/exp35.  (The ghost alpha=k0 and the
    m=4/6 CAB measurements are read from exp9_cab_audit.json; exp35 repeats
    them.)
  * R_b (incoherent power average, eq. 24), the coherent amplitude
    integral, and the amplitude and power-fraction relative errors.

Output: ``data/exp40_baselines.json``,
        ``figures/exp40_baselines.png`` (used as Fig. 1)."""
import os
import sys
import json
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pecore as pc
from pecore.cab import relation_reflection, PE2DCAB

DAT = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(DAT, "exp40_baselines.json")

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125
ZMAX = 100.0
NZ = int(round(ZMAX / DZ))
Z = np.arange(NZ) * DZ
Z0 = 50.0
WAIST = 10.0
ANG = [5, 10, 15, 20, 25, 30]
NU = K0 * DZ
BAND = (5.0, 30.0)
TH = np.linspace(BAND[0], BAND[1], 4001)
KD = NU * np.sin(np.deg2rad(TH))
ZP = np.exp(1j * KD)

DES = json.load(open(os.path.join(DAT, "cab_design.json")))["design"]
CAB = {r["m"]: np.array([complex(a, b) for a, b in
                         zip(r["c_re"], r["c_im"])]) for r in DES}
EXP9 = json.load(open(os.path.join(DAT, "exp9_cab_audit.json")))["angle_sweep"]


# --------------------------------------------------------------------------
def beam(theta, waist=WAIST, z0=Z0):
    kz = K0 * np.sin(np.deg2rad(theta))
    u = np.exp(-((Z - z0) / waist) ** 2) * np.exp(1j * kz * Z)
    u = u.astype(complex)
    u[0] = 0.0
    return u


def nsteps_for(theta, waist=WAIST, z0=Z0):
    x_end = (ZMAX + 4.0 * waist - z0) / np.tan(np.deg2rad(theta))
    return int(round(x_end / DX))


def R_b(Rfun, theta0, waist=WAIST, npts=20001):
    """Beam-spectrum weighted power average sqrt(<R^2>) (eq. 24)."""
    kz0 = K0 * np.sin(np.deg2rad(theta0))
    kz = np.linspace(kz0 - 5.0 / waist, kz0 + 5.0 / waist, npts)
    th = np.arcsin(np.clip(kz / K0, -1.0, 1.0))
    kd = K0 * np.sin(th) * DZ
    R = Rfun(kd)
    w = np.exp(-(kz - kz0) ** 2 * waist ** 2 / 2.0)
    Rb = float(np.sqrt(np.sum(R ** 2 * w) / np.sum(w)))
    Rc = float(np.sum(R * np.exp(-(kz - kz0) ** 2 * waist ** 2 / 4.0))
               / np.sum(np.exp(-(kz - kz0) ** 2 * waist ** 2 / 4.0)))
    return Rb, Rc


# ---- first-order row with a complex alpha --------------------------------
def R_ghost(alpha):
    def f(kd):
        x = np.sin(kd)
        a = alpha * DZ
        return np.abs(x - a) / np.abs(x + a)
    return f


def bandmax(Rfun):
    R = Rfun(KD)
    j = int(np.argmax(R))
    return float(R[j]), float(TH[j])


# ---- minimax over a complex alpha (2 real parameters) --------------------
def design_complex_alpha():
    def obj(v):
        ar, ai = v
        R = R_ghost((ar + 1j * ai) / DZ)(KD)
        return float(np.max(R))

    res = minimize(obj, [0.21 * K0, 0.0], method="Nelder-Mead",
                   options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 50000})
    ar, ai = res.x
    # global check on a grid
    best = (1e9, None)
    for arr in np.linspace(0.15 * K0, 0.27 * K0, 121):
        for aii in np.linspace(-0.05 * K0, 0.05 * K0, 81):
            R = R_ghost((arr + 1j * aii) / DZ)(KD)
            m = float(np.max(R))
            if m < best[0]:
                best = (m, (arr, aii))
    if best[0] < res.fun:
        ar, ai = best[1]
        val = best[0]
    else:
        val = float(res.fun)
    alpha = ar + 1j * ai
    return {"alpha_re": float(ar), "alpha_im": float(ai),
            "alpha_over_k0_re": float(ar / K0),
            "alpha_over_k0_im": float(ai / K0),
            "maxR_dB": float(20 * np.log10(val)),
            "R_at_deg": {str(a): float(R_ghost(alpha)(NU * np.sin(np.deg2rad(a))))
                         for a in ANG}}


# ---- single-pole Schur row: psi_{N+1} + c1 psi_N = 0, root r = -c1 ---------
def R_single(r):
    def f(kd):
        z = np.exp(1j * kd)
        return np.abs(z - r) / np.abs(1.0 - r * z)
    return f


def design_single_pole(delta=1e-3):
    def obj(v):
        rho, phi = v
        if rho < 0.0 or rho > 1.0 - delta:
            return 10.0
        return float(np.max(R_single(rho * np.exp(1j * phi))(KD)))

    best = (1e9, None)
    for rho in np.linspace(0.5, 1.0 - delta, 40):
        for phi in np.linspace(np.deg2rad(1.0), np.deg2rad(25.0), 120):
            val = obj((rho, phi))
            if val < best[0]:
                best = (val, (rho, phi))
    res = minimize(obj, best[1], method="Nelder-Mead",
                   options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 50000})
    rho, phi = res.x
    r = rho * np.exp(1j * phi)
    c1 = -r
    return {"rho": float(rho), "phi_deg": float(np.degrees(phi)),
            "maxR_dB": float(20 * np.log10(res.fun)),
            "c1_re": float(c1.real), "c1_im": float(c1.imag),
            "R_at_deg": {str(a): float(R_single(r)(NU * np.sin(np.deg2rad(a))))
                         for a in ANG}}


# ---- marching measurement -------------------------------------------------
def measure(kind, theta, alpha=None, c=None):
    nst = nsteps_for(theta)
    u = beam(theta)
    p0 = float(np.sum(np.abs(u) ** 2))
    t0 = time.time()
    if kind == "ghost":
        m = pc.PE2D(K0, DZ, NZ, DX, top="robin", alpha0=alpha)
        for _ in range(nst):
            u = m.step(u)
    elif kind == "cab":
        m = PE2DCAB(K0, DZ, NZ, DX, c)
        for _ in range(nst):
            u = m.step(u)
    else:
        raise ValueError(kind)
    wall = time.time() - t0
    pr = float(np.sum(np.abs(u) ** 2) / p0)
    return {"theta": theta, "nsteps": nst, "R_meas": float(np.sqrt(max(pr, 0.0))),
            "power_res": pr, "wall_s": wall}


def main():
    t00 = time.time()
    out = {"config": {"f_Hz": 1e9, "k0": K0, "dz": DZ, "dx": DX, "Zmax_m": ZMAX,
                      "Nz": NZ, "z0_m": Z0, "waist_m": WAIST,
                      "band_deg": list(BAND), "angles_deg": ANG,
                      "nu": NU, "delta": 1e-3},
           "note": ("Fair one-coefficient baselines, first-order zero positions "
                    "and the Q8 error definition.  The coherent amplitude "
                    "integral is not the quantity the energy measurement "
                    "sees; it is reported only for comparison.")}

    # ---- Q1: zero positions ---------------------------------------------
    zeros = []
    for n in (0.5, 1.0, float(NU)):
        row = {"k0dz": float(n)}
        if n <= 1.0:
            kzd = float(np.arcsin(n))
            row.update({"kz_dz": kzd, "sin_theta": float(kzd / n),
                        "theta_deg": (float(np.degrees(np.arcsin(kzd / n)))
                                      if kzd / n <= 1.0 else None),
                        "physical": bool(kzd / n <= 1.0)})
        else:
            row.update({"kz_dz": None, "sin_theta": None, "theta_deg": None,
                        "physical": False,
                        "note": "sin(kz dz)=k0 dz>1: no real zero"})
        zeros.append(row)
    out["zero_positions"] = zeros

    # ---- analytic baselines ---------------------------------------------
    baselines = {}
    a0 = K0 * DZ
    Rg0 = R_ghost(K0)
    m0, tm0 = bandmax(Rg0)
    baselines["ghost_alpha_k0"] = {
        "free_real_params": 1, "free_complex_params": 1, "schur": False,
        "alpha_over_k0": 1.0, "alpha_dz": float(a0),
        "maxR_dB": float(20 * np.log10(m0)), "theta_at_max_deg": tm0,
        "R_at_deg": {str(a): float(Rg0(NU * np.sin(np.deg2rad(a)))) for a in ANG},
        "Rb_at_deg": {str(a): R_b(Rg0, a)[0] for a in ANG},
    "note": "the paper's standard choice; worst single-parameter choice"}

    # optimal real alpha: equal ripple at the band edges, a=sqrt(x1*x2)
    x1 = float(np.sin(NU * np.sin(np.deg2rad(5.0))))
    x2 = float(np.sin(NU * np.sin(np.deg2rad(30.0))))
    a_opt = float(np.sqrt(x1 * x2))
    alpha_opt = a_opt / DZ
    Rg = R_ghost(alpha_opt)
    mg, tg = bandmax(Rg)
    baselines["ghost_alpha_tuned"] = {
        "free_real_params": 1, "free_complex_params": 1, "schur": False,
        "alpha_over_k0": float(alpha_opt / K0), "alpha": float(alpha_opt),
        "alpha_dz": float(a_opt), "maxR_dB": float(20 * np.log10(mg)),
        "theta_at_max_deg": tg,
        "R_at_deg": {str(a): float(Rg(NU * np.sin(np.deg2rad(a)))) for a in ANG},
        "Rb_at_deg": {str(a): R_b(Rg, a)[0] for a in ANG},
        "continuous_estimate": {"alpha_over_k0": float(
            np.sqrt(np.sin(np.deg2rad(5.0)) * np.sin(np.deg2rad(30.0)))),
            "maxR_dB": float(20 * np.log10(
                (0.5 - np.sqrt(np.sin(np.deg2rad(5.0)) * 0.5))
                / (0.5 + np.sqrt(np.sin(np.deg2rad(5.0)) * 0.5))))},
        "note": "exact discrete equal-ripple optimum at the working grid"}

    ca = design_complex_alpha()
    ca["schur"] = False
    ca["free_complex_params"] = 1
    Rca = R_ghost((ca["alpha_re"] + 1j * ca["alpha_im"]) / DZ)
    ca["Rb_at_deg"] = {str(a): R_b(Rca, a)[0] for a in ANG}
    baselines["ghost_alpha_complex_minimax"] = ca

    sp = design_single_pole()
    sp.update({"free_real_params": 1, "free_complex_params": 1,
               "schur": True, "maxR_dB": sp["maxR_dB"]})
    r = sp["rho"] * np.exp(1j * np.deg2rad(sp["phi_deg"]))
    sp["Rb_at_deg"] = {str(a): R_b(R_single(r), a)[0] for a in ANG}
    baselines["single_pole_schur"] = sp

    for m in (2, 3, 4, 5, 6):
        Rf = (lambda c: (lambda kd: relation_reflection(c, kd)))(CAB[m])
        mm_, tt_ = bandmax(Rf)
        baselines[f"cab_m{m}"] = {
            "free_real_params": 2 * m, "free_complex_params": m,
            "schur": True, "maxR_dB": float(20 * np.log10(mm_)),
            "theta_at_max_deg": tt_,
            "R_at_deg": {str(a): float(Rf(NU * np.sin(np.deg2rad(a))))
                         for a in ANG},
            "Rb_at_deg": {str(a): R_b(Rf, a)[0] for a in ANG},
            "roots_max_abs": float(np.max(np.abs(np.roots(
                np.r_[1.0, CAB[m]]))))}
    out["baselines"] = baselines

    # ---- measured reflection of the tuned ghost row and m=2 CAB -----------
    print("== measured tuned ghost row ==", flush=True)
    meas = {}
    for th in ANG:
        rec = measure("ghost", th, alpha=alpha_opt)
        meas[f"tuned_{th}"] = rec
        print(f"  tuned alpha, theta={th:2d}: R={rec['R_meas']:.4e} "
              f"({20*np.log10(rec['R_meas']):6.2f} dB) {rec['wall_s']:.1f}s",
              flush=True)
    print("== measured CAB m=2 ==", flush=True)
    for th in ANG:
        rec = measure("cab", th, c=CAB[2])
        meas[f"cab2_{th}"] = rec
        print(f"  CAB m=2, theta={th:2d}: R={rec['R_meas']:.4e} "
              f"({20*np.log10(rec['R_meas']):6.2f} dB) {rec['wall_s']:.1f}s",
              flush=True)
    out["measured"] = meas

    # ---- Q8: prediction, measurement, coherent integral -------------------
    q8 = {}
    for m in (4, 6):
        Rf = (lambda c: (lambda kd: relation_reflection(c, kd)))(CAB[m])
        rows = []
        for th in ANG:
            Rb, Rc = R_b(Rf, th)
            Rmeas = float(EXP9[f"cab{m}"]["R_meas"][ANG.index(th)])
            rows.append({
                "theta": th, "R_pred": Rb, "R_coh": Rc, "R_meas": Rmeas,
                "rel_err_R": float((Rmeas - Rb) / Rb),
                "rel_err_power": float((Rmeas ** 2 - Rb ** 2) / Rb ** 2),
                "coh_vs_meas_rel": float((Rc - Rmeas) / Rmeas)})
        q8[f"m{m}"] = rows
    out["q8"] = q8

    # ---- figure: order convergence with one-coefficient baselines ---------
    order = json.load(open(os.path.join(DAT, "cab_order_convergence.json")))
    ms = np.array([r["m"] for r in order["designs"]], dtype=float)
    Rs = np.array([r["maxR"] for r in order["designs"]], dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax1.semilogy(ms, Rs, "o-", ms=5, color="C0", lw=1.2, label="CAB design")
    ax1.axhline(m0, color="0.45", ls="--", lw=1.0,
                label=r"ghost, $\alpha=k_0$")
    ax1.axhline(mg, color="C3", ls="-.", lw=1.1,
                label=r"ghost, $\alpha=0.204k_0$")
    ax1.axhline(10 ** (sp["maxR_dB"] / 20), color="C2", ls=":", lw=1.2,
                label="single pole, Schur")
    ax1.set_xlabel("recurrence order $m$")
    ax1.set_ylabel(r"band maximum $\max|R|$")
    ax1.set_xlim(1.8, 10.2)
    ax1.set_ylim(1e-6, 3)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=5.6, loc="lower left")
    ax1.set_title("(a) band maximum and one-coefficient baselines", fontsize=8)

    ax2.semilogy(TH, Rg0(KD), "--", color="0.45", lw=1.1,
                 label=r"ghost, $\alpha=k_0$")
    ax2.semilogy(TH, Rg(KD), "-.", color="C3", lw=1.2,
                 label=r"ghost, $\alpha=0.204k_0$")
    ax2.semilogy(TH, R_single(r)(KD), ":", color="C2", lw=1.4,
                 label="single pole, Schur")
    for m, col in ((2, "C4"), (4, "C0"), (6, "C1")):
        ax2.semilogy(TH, relation_reflection(CAB[m], KD), "-", color=col,
                     lw=1.3, label=f"CAB $m={m}$")
    ax2.set_xlabel(r"elevation $\theta$ (deg)")
    ax2.set_ylabel(r"$|R(\theta)|$")
    ax2.set_xlim(5, 30)
    ax2.set_ylim(1e-5, 2)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=5.0, ncol=2, loc="lower left")
    ax2.set_title("(b) reflection over the design band", fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "exp40_baselines.png"), dpi=220,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, "exp40_baselines.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT} in {time.time()-t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
