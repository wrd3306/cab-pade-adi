# -*- coding: utf-8 -*-
"""exp10 -- assembly check for the m-band CAB upper row.

Question: does the banded z-sweep implement exactly the intended m-th order
one-sided relation

    psi_{N+1} + c_1 psi_N + ... + c_m psi_{N+1-m} = 0

with the interior Pade operator at the last row?  Three independent checks:

1. ``ab`` -> dense and compare with a dense matrix assembled directly from the
   relation; then compare ``solve_banded`` with ``np.linalg.solve`` on the same
   right-hand side.  Must agree to ~1e-12.
2. Pure-mode identity: for ``v_i = lambda^i`` the last row must equal
   ``(1 + c_L mu) v_N`` to machine precision when ``P(lambda)=0``, and must
   differ by exactly ``-c_L D_z lambda^{N+1-m} P(lambda)`` for a generic
   ``lambda`` (this is the extrapolation defect that generates the reflection).
3. The same identity for the explicit (right-hand-side) elimination.

A diagnostic assembly that omits the ``1`` on the last-row diagonal is also
measured; the boundary row is then dominated by the O(1) off-diagonal terms and
the march diverges."""
import os, sys, json
import numpy as np
from scipy.linalg import solve_banded

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pecore.cab import PE2DCAB, coeffs_from_roots
from pecore.pade import PADE22

DAT = os.path.join(HERE, "data")
os.makedirs(DAT, exist_ok=True)

K0 = 2 * np.pi * 1e9 / 3e8
DZ = 0.05
DX = 0.125


def band_to_dense(ab, Nz, m):
    A = np.zeros((Nz, Nz), dtype=complex)
    for i in range(Nz):
        for j in range(max(0, i - m), min(Nz, i + 2)):
            k = 1 + i - j
            if 0 <= k <= m + 1:
                A[i, j] = ab[k, j]
    return A


def dense_from_relation(c, cL, Dz, Nz):
    """Directly assembled: interior rows + last row with psi_{N+1} eliminated."""
    m = len(c)
    off = cL * Dz
    A = np.zeros((Nz, Nz), dtype=complex)
    for i in range(1, Nz - 1):
        A[i, i] = 1.0 - 2.0 * off
        A[i, i - 1] = off
        A[i, i + 1] = off
    A[0, 0] = 1.0
    iN = Nz - 1
    A[iN, iN] = 1.0 - 2.0 * off - off * c[0]
    A[iN, iN - 1] = off - off * c[1]
    for j in range(3, m + 1):
        A[iN, iN - (j - 1)] = -off * c[j - 1]
    return A


def check(m, Nz, seed):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.85, 0.999, m)
    phi = rng.uniform(-0.6, 0.6, m)
    c = coeffs_from_roots(rho, phi)
    cL = PADE22[1][0] - 0.5j * K0 * DX * PADE22[0][0]
    mc = PE2DCAB(K0, DZ, Nz, DX, c)
    ab = mc._build(cL)
    A = dense_from_relation(c, cL, mc.Dz, Nz)
    Ad = band_to_dense(ab, Nz, m)
    b = rng.standard_normal(Nz) + 1j * rng.standard_normal(Nz)
    xb = solve_banded((m, 1), ab, b)
    xd = np.linalg.solve(A, b)

    # ---- diagnostic assembly with the leading diagonal 1 omitted
    mc_old = PE2DCAB(K0, DZ, Nz, DX, c, omit_leading_one=True)
    xo = solve_banded((m, 1), mc_old._build(cL), b)

    # ---- pure-mode check on the last row
    iN = Nz - 1
    off = cL * mc.Dz
    i = np.arange(Nz)
    errs = {}
    lam0 = np.exp(1j * K0 * np.sin(np.radians(20.0)) * DZ)   # generic mode
    for tag, lam in (("root", np.roots(np.r_[1.0, c])[0]), ("generic", lam0)):
        v = lam ** i
        P = lam ** m + np.sum(c * lam ** (m - 1 - np.arange(m)))
        mu = mc.Dz * (lam + 1.0 / lam - 2.0)
        lhs = (A@v)[iN]
        rhs = (1.0 + cL * mu) * v[iN]
        defect = -off * lam ** (iN + 1 - m) * P
        errs[tag] = dict(P=float(abs(P)),
                         lhs_minus_operator=complex(lhs),
                         defect_pred=complex(defect),
                         err=float(abs(lhs - rhs - defect)))

    # ---- explicit-side check: rhs_N - true_interior_rhs = -c_R D_z lambda^{N+1-m} P
    iN = Nz - 1
    lam = lam0
    v = lam ** i
    P = lam ** m + np.sum(c * lam ** (m - 1 - np.arange(m)))
    rhsN = mc._rhs(v, cL)[iN]                      # use same c as cR for the test
    rhs_true = v[iN] + off * (lam ** (iN + 1) - 2 * v[iN] + v[iN - 1])
    rhs_pred = -off * lam ** (iN + 1 - m) * P
    rhs_err = abs((rhsN - rhs_true) - rhs_pred)

    return dict(m=int(m), Nz=int(Nz),
                max_abs_matrix_diff=float(np.max(np.abs(Ad - A))),
                max_abs_solve_diff=float(np.max(np.abs(xb - xd))),
                legacy_max_abs_solve_diff=float(np.max(np.abs(xo - xd))),
                mode_root_err=errs["root"]["err"],
                mode_generic_err=errs["generic"]["err"],
                rhs_defect_err=float(rhs_err))


rows = []
for m in (2, 3, 4, 5, 6):
    for Nz in (40, 200):
        r = check(m, Nz, seed=100 * m + Nz)
        rows.append(r)
        print(f"m={m} Nz={Nz:4d}: band-vs-dense solve {r['max_abs_solve_diff']:.2e}"
              f" | matrix {r['max_abs_matrix_diff']:.2e}"
              f" | mode(root) {r['mode_root_err']:.2e}"
              f" | mode(generic) {r['mode_generic_err']:.2e}"
              f" | rhs {r['rhs_defect_err']:.2e}"
              f" | legacy {r['legacy_max_abs_solve_diff']:.2e}")

worst = max(r["max_abs_solve_diff"] for r in rows)
worst_mode = max(max(r["mode_root_err"], r["mode_generic_err"]) for r in rows)
legacy = min(r["legacy_max_abs_solve_diff"] for r in rows)
print(f"\nworst banded-vs-dense solve error = {worst:.3e}")
print(f"worst pure-mode last-row error    = {worst_mode:.3e}")
print(f"omitted-one (missing diagonal 1) error = {legacy:.3e}  -> O(1)")
assert worst < 1e-11, "banded assembly does not match the dense relation"
assert worst_mode < 1e-11, "last row does not reproduce the intended relation"

with open(os.path.join(DAT, "exp10_cab_assembly.json"), "w") as f:
    json.dump({"checks": rows, "worst_solve_error": worst,
               "worst_mode_error": worst_mode,
               "legacy_error": legacy,
               "note": ("diagnostic assembly omits the +1 on the last-row diagonal; "
                        "the canonical row uses ab[row(iN,iN),iN] = 1 + (-c1-2)*off")}, f, indent=1)
print("wrote data/exp10_cab_assembly.json")
