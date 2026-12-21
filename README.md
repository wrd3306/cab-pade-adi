# cab-pade-adi

Solver, experiment scripts, data records and figures for a compact absorbing
boundary (CAB) in split-step Padé alternating-direction-implicit
parabolic-equation (ADI-PE) schemes.  The repository accompanies the paper
*A Compact Absorbing Boundary for Split-Step Padé ADI Parabolic-Equation
Schemes: Discrete Reflection Law and a Local Design* (Ruidong Wang, Chao Han,
Meiru Wang, Xingning Jia).  The paper and supplementary material are
published separately and are not part of this repository.

The solver and all experiments depend only on Python 3.13 and the standard
scientific stack.  Every number quoted in the paper is a field of one of the
JSON records in `data/`; the scripts that write those records and the figures
are in the repository root.  A SHA-256 manifest of every file is in
`MANIFEST.sha256`.

## Repository layout

```
pecore/              solver package: Padé/Cayley steps, 2-D and 3-D ADI marchers,
                     CAB and first-order ghost rows, stretched cap, SSFT
                     references, terrain surface, energy identity, metrics
exp*.py              experiment, design, verification and figure scripts
fig_exp18.py         shared terrain-figure module (imported by exp18/20/45)
run_all.py           runs tests_smoke.py and every experiment in order
tests_smoke.py       smoke tests of the solver core
data/                JSON records, NPZ field arrays and NPY singular vectors
figures/             PNG/PDF figures produced by the scripts
LICENSE              MIT licence
CITATION.cff         citation metadata (release 1.0.2)
MANIFEST.sha256      SHA-256 of every file except the manifest itself
requirements.txt     pinned environment
```

## Environment

The records and figures were produced with:

| Package | Pinned |
|---|---|
| Python | 3.13.3 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

Install with `python -m pip install -r requirements.txt`.  On Windows set
`PYTHONIOENCODING=utf-8`.  Timings in the records were taken single-threaded;
set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for
comparable numbers (`run_all.py` sets these for its child processes).

## Running

```bash
python tests_smoke.py          # solver smoke tests (a few seconds)
python run_all.py              # smoke tests + every experiment, in order
```

`run_all.py` writes each script's console output to `run_all.log` and stops at
the first failure.  The full set is long: the 3-D terrain and duct runs, the
50 km domain-height scan and the full-wave anchors dominate; `exp51_cost_basis.py`
(about 3 min) and `exp49_anchor_5deg.py` (about 4 min) are the longest single
steps.  Every input record is already in `data/`, so any script can also be
run on its own, for example:

```bash
python exp8_cab_design.py      # working design: seed 7, 16 starts, m = 4
python exp52_order_fit.py      # dB-form order fit and Fig. 1
python exp46_low_angle.py      # low-angle reflection and crossover
python exp47_second_reference.py
python exp48_theta_convergence.py    # constant-theta surface convergence
python exp48b_surface_isolation.py
python exp51_cost_basis.py     # unified cost basis (about 3 min)
```

Scripts read their inputs from `data/` and write their records to `data/` and
figures to `figures/`.  The design protocol and seed are set in
`exp8_cab_design.py` and `exp38_design_workflow.py`; the minimax settings are
recorded in each design record.

## Experiments and outputs

| Script | Records in `data/` | Figure(s) in `figures/` |
|---|---|---|
| `exp1_halfstep.py` | `exp1_halfstep.json` | `exp1_halfstep_phase.png` |
| `exp2_reflection.py` | `exp2_reflection.json` | `exp2_reflection.png` |
| `exp3_duct.py` | `exp3_duct.json` | `exp3_duct.png` |
| `exp4_angle.py` | `exp4_angle.json` | `exp4_angle.png` |
| `exp5_convergence.py` | `exp5_convergence.json` | `exp5_convergence.png` |
| `exp6_cost.py` | `exp6_cost.json` | --- |
| `exp7_3d_cap.py` | `exp7_3d_cap.json` | `exp7_3d_cap.png` |
| `exp8_cab_design.py` | `cab_design.json` | --- |
| `exp9_cab_audit.py` | `exp9_cab_audit.json` | --- |
| `exp10_cab_assembly.py` | `exp10_cab_assembly.json` | --- |
| `exp12_ghost_stability.py` | `exp12_ghost_stability.json` | --- |
| `exp12_plot_stability.py` | reads `exp12_ghost_stability.json`, `exp9_cab_audit.json` | `exp12_stability.png` |
| `exp13_reference_power.py` | `exp13_reference_power.json` | --- |
| `exp14_3d_cab.py` | `exp14_3d_cab.json` | `exp14_3d_cab.png` |
| `exp15_cab_grid_scaling.py` | `cab_grid_scaling.json` | `exp15_grid_scaling.png` |
| `exp16_cab_order.py` | `cab_order_convergence.json` | `exp16_order_convergence.png` |
| `exp18_3d_terrain.py` | `exp18_3d_terrain.json` | `exp18_3d_terrain.png` |
| `exp19_terrain_convergence.py` | `exp19_terrain_convergence.json` | `exp19_terrain_convergence.png` |
| `exp20_terrain_cutcell.py` | `exp20_3d_terrain_cutcell.json` | `exp20_3d_terrain_cutcell.png` |
| `exp21_cab_family.py` | `cab_design_family.json` | --- |
| `exp22_cab_spectrum.py` | `exp22_cab_spectrum.json` | --- |
| `exp22b_design_repeat.py` | `exp22b_design_repeat.json` | --- |
| `exp23_fullwave_anchor.py` | `exp23_fullwave_anchor.json`, `exp23_fdfd_field.npz` | --- |
| `exp24_duct_pml.py` | `exp24_duct_pml.json` | --- |
| `exp25_ny_convergence.py` | `exp25_ny_convergence.json` | --- |
| `exp25b_report.py` | updates `exp25_ny_convergence.json` (`metrics`, `cross_Ny`) | --- |
| `exp26_taper_reflection.py` | `exp26_taper_reflection.json` | --- |
| `exp27_reference_spread.py` | `exp27_reference_spread.json` | --- |
| `exp27_figures.py` | reads stored records | `exp16_order_convergence.png`, `exp1_halfstep_phase.png/.pdf`, `exp22_cab_band.png/.pdf` |
| `exp28_zmax_sensitivity.py` | `exp28_zmax_sensitivity.json` | `exp28_zmax_sensitivity.png` |
| `exp28_figures.py` | reads `exp28_zmax_sensitivity.json` | `exp28_zmax.png`, `exp28_zmax.pdf` |
| `exp29_ghost_terrain_control.py` | `exp29_ghost_terrain_control.json` | --- |
| `exp30_energy_identity.py` | `exp30_energy_identity.json` | --- |
| `exp31_ghost_assembly.py` | `exp31_ghost_assembly.json` | --- |
| `exp31_figures.py` | reads `exp31_ghost_assembly.json`, `exp12_ghost_stability.json`, `exp2_reflection.json` | `exp31_ghost_assembly.png/.pdf` |
| `exp32_anchor_working_grid.py` | `exp32_anchor_working_grid.json`, `exp32_fdfd_field.npz` | --- |
| `exp33_worst_stability.py` | `exp33_worst_stability.json`, `exp33_sv_m4.npy`, `exp33_sv_m6.npy` | --- |
| `exp33_figures.py` | reads `exp33_worst_stability.json` | `exp33_worst_stability.png` |
| `exp34_delta_robustness.py` | `exp34_delta_robustness.json`, `exp34_sv_*.npy` | `exp34_delta_robustness.png` |
| `exp35_dtn_benchmark.py` | `exp35_dtn_benchmark.json` | --- |
| `exp35b_dtn_timing.py` | `exp35b_dtn_timing.json` | --- |
| `exp35_figures.py` | reads `exp35_dtn_benchmark.json`, `exp35b_dtn_timing.json` | `exp35_dtn_comparison.png` |
| `exp36_3d_timing.py` | `exp36_3d_timing.json` | `exp36_3d_timing.png` |
| `exp37_strong_gradient.py` | `exp37_strong_gradient.json` | --- |
| `exp37_figures.py` | reads `exp37_strong_gradient.json` | `exp37_strong_gradient.png` |
| `exp37b_beam_gradient.py` | `exp37b_beam_gradient.json` | --- |
| `exp38_design_workflow.py` | `exp38_design_workflow.json` | --- |
| `exp39_cap_sigma.py` | `exp39_cap_sigma.json` | `exp39_cap_tradeoff.png` |
| `exp40_baselines.py` | `exp40_baselines.json` | `exp40_baselines.png/.pdf` |
| `exp41_equal_unknowns.py` | `exp41_equal_unknowns.json` | --- |
| `exp42_true3d_duct.py` | `exp42_true3d_duct.json` | `exp42_true3d_duct.png/.pdf` |
| `exp43_stability_bound.py` | `exp43_stability_bound.json` | --- |
| `exp44_cost_figure.py` | `exp44_cost_figure.json` | `exp44_cost_unknowns.png/.pdf` |
| `exp45_terrain_fig600.py` | reads `exp20_3d_terrain_cutcell.json` | `exp20_3d_terrain_cutcell_600.png` |
| `exp46_low_angle.py` | `exp46_low_angle.json` | --- |
| `exp47_second_reference.py` | `exp47_second_reference.json` | --- |
| `exp48_theta_convergence.py` | `exp48_theta_convergence.json` | --- |
| `exp48b_surface_isolation.py` | `exp48b_surface_isolation.json` | --- |
| `exp49_anchor_5deg.py` | `exp49_anchor_5deg.json`, `exp49_fdfd_field.npz` | --- |
| `exp50_pml_tuning.py` | console output only | --- |
| `exp51_cost_basis.py` | `exp51_cost_basis.json` | `exp51_cost_basis.png/.pdf` |
| `exp52_order_fit.py` | `exp52_order_fit.json` | `exp52_order_fit.png/.pdf` |
| `exp53_duct_fields.py` | `exp53_duct_fields.json` | `exp53_duct_fields.png/.pdf` |

`fig_exp18.py` is a shared drawing module, not a standalone experiment.
`flat_baseline.npz` is the stored flat-surface baseline read by `exp18`,
`exp19` and `exp20`; `cab_design.json` and `cab_grid_scaling.json` are the
design inputs read by most comparison scripts.  `exp48_theta_convergence.py`
performs the constant-θ surface-convergence test.

## Solver notes

* **First-order ghost row.**  The default assembly keeps the interior coupling
  `A[N-2,N-1]`; this is the assembly used by all comparison records.  The
  `legacy_ghost=True` option of the 2-D and 3-D marchers selects the
  zeroed-coupling storage, which sets that entry to zero and is unstable on the
  resolved grids.  It is retained as a diagnostic and is used only by `exp12`
  and `exp31`.  JSON fields whose names contain `legacy` (for example
  `ghost_legacy`, `legacy_dx5`) hold that diagnostic variant and are kept under
  the names used when the records were written.
* **Refraction half step.**  The default is the Strang half step
  `exp(i k0 dx (n^2-1)/4)` at each end.  `both_full_refr=True` applies the full
  narrow-angle phase at both ends (twice the correct phase) for the comparison
  in `exp1_halfstep.py`.
* **CAB assembly.**  The default keeps the leading `1` on the last-row
  diagonal; `omit_leading_one=True` omits it and is used only as the diagnostic
  in `exp10_cab_assembly.py`.
* **Terrain.**  `terrain="staircase"` snaps the surface to the nearest grid
  row; `terrain="cutcell"` keeps the exact fractional height (the sub-cell
  stencil of `pecore/terrain.py`).  The substrate is pressure-release (PEC).
* **Nonlocal comparison.**  `pecore/dtn.py` is a calibrated scalar causal FIR
  with `K = 128` taps; it is not the matrix-valued Ehrhardt–Zisowsky /
  Zebic-Le Hyaric DtN.

## Data records

The JSON records store the configuration, the measured values and the
comparisons used in the paper; the NPZ files store full-wave fields
(`exp23`, `exp32`, `exp49`) and the flat baseline; the NPY files store leading
singular vectors (`exp33`, `exp34`).  Records that were regenerated with the
canonical assembly carry the plain names used in the table above; records of
the zeroed-coupling diagnostic remain only inside the comparison records they
belong to.  `MANIFEST.sha256` lists the SHA-256 of every file except the
manifest itself:

```bash
sha256sum -c MANIFEST.sha256              # Linux / macOS
Get-FileHash -Algorithm SHA256 -Path (Get-Content MANIFEST.sha256)   # per file on Windows
```

On Windows, `certutil -hashfile <file> SHA256` or a short PowerShell loop over
the manifest lines verifies individual entries.

## Figures

`figures/` contains the final PNG/PDF figures produced by the scripts in the
table, including the vector files used in the paper
(`exp52_order_fit.pdf`, `exp22_cab_band.pdf`, `exp51_cost_basis.pdf`,
`exp42_true3d_duct.pdf`, `exp53_duct_fields.pdf`).  The 600 dpi terrain map is
`exp20_3d_terrain_cutcell_600.png`.  Release v1.0.1 re-rendered the nine
manuscript figures at the journal lettering size; release v1.0.2 moves the
Fig. 1(b) legend clear of the curves and distinguishes the cap-80 and
cap-100 markers in Fig. 2(a).  These are presentation-only changes; the data,
scripts and all quoted numbers are unchanged from v1.0.0.

## License

MIT; see `LICENSE`.

## Citation

Cite the paper and this repository; `CITATION.cff` gives the metadata.  The
archived releases are available under the concept DOI
<https://doi.org/10.5281/zenodo.25384438> (latest: release v1.0.2).

## DOI

Concept DOI (all versions): <https://doi.org/10.5281/zenodo.25384438>.
Release v1.0.2: <https://doi.org/10.5281/zenodo.25478277>; release v1.0.1:
<https://doi.org/10.5281/zenodo.25476602>; release v1.0.0:
<https://doi.org/10.5281/zenodo.25384439>.  The repository and its SHA-256
manifest are fixed at each release; later changes are issued as new versions
under the same concept DOI.  The Zenodo archive is split into three parts
(code, data, figures); the three large raw field arrays
(`data/exp49_fdfd_field.npz`, `data/exp23_fdfd_field.npz`,
`data/exp32_fdfd_field.npz`) remain in this GitHub release and are not
duplicated in the archive.
