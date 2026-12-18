# -*- coding: utf-8 -*-
"""Run the smoke tests and every experiment in order.

Each experiment writes its numbers to ``data/`` and its figure to
``figures/``.  The console output is mirrored to ``run_all.log``.  The full
set is long (the 3-D, 50 km and full-wave runs dominate); individual scripts
can be run on their own because every input record is already in ``data/``.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    # smoke tests of the solver core
    "tests_smoke.py",
    # design, interior scheme, cost and spectral reference
    "exp1_halfstep.py",
    "exp2_reflection.py",
    "exp8_cab_design.py",
    "exp4_angle.py",
    "exp5_convergence.py",
    "exp6_cost.py",
    "exp9_cab_audit.py",
    "exp10_cab_assembly.py",
    "exp13_reference_power.py",
    "exp15_cab_grid_scaling.py",
    "exp16_cab_order.py",
    "exp21_cab_family.py",
    "exp22_cab_spectrum.py",
    "exp22b_design_repeat.py",
    "exp26_taper_reflection.py",
    # first-order-row assembly, spectrum and stability
    "exp31_ghost_assembly.py",
    "exp12_ghost_stability.py",
    "exp12_plot_stability.py",
    "exp31_figures.py",
    "exp30_energy_identity.py",
    "exp32_anchor_working_grid.py",
    "exp23_fullwave_anchor.py",
    # 2-D and 3-D comparisons, terrain and domain height
    "exp3_duct.py",
    "exp7_3d_cap.py",
    "exp14_3d_cab.py",
    "exp17_3d_range_duct.py",
    "exp18_3d_terrain.py",
    "exp19_terrain_convergence.py",
    "exp20_terrain_cutcell.py",
    "exp45_terrain_fig600.py",
    "exp24_duct_pml.py",
    "exp25_ny_convergence.py",
    "exp25b_report.py",
    "exp27_reference_spread.py",
    "exp28_zmax_sensitivity.py",
    "exp28_figures.py",
    "exp29_ghost_terrain_control.py",
    "exp33_worst_stability.py",
    "exp33_figures.py",
    "exp34_delta_robustness.py",
    "exp35_dtn_benchmark.py",
    "exp35b_dtn_timing.py",
    "exp35_figures.py",
    "exp36_3d_timing.py",
    "exp37_strong_gradient.py",
    "exp37_figures.py",
    "exp37b_beam_gradient.py",
    # workflow, low-angle study, full-wave anchor and cost basis
    "exp38_design_workflow.py",
    "exp39_cap_sigma.py",
    "exp40_baselines.py",
    "exp46_low_angle.py",
    "exp50_pml_tuning.py",
    "exp49_anchor_5deg.py",
    "exp41_equal_unknowns.py",
    "exp42_true3d_duct.py",
    "exp43_stability_bound.py",
    "exp44_cost_figure.py",
    "exp47_second_reference.py",
    "exp48_theta_convergence.py",
    "exp48b_surface_isolation.py",
    "exp51_cost_basis.py",
    "exp52_order_fit.py",
    "exp53_duct_fields.py",
    "exp27_figures.py",
]
LOG = os.path.join(HERE, "run_all.log")


def main():
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    with open(LOG, "w", encoding="utf-8") as logf:
        for s in SCRIPTS:
            print("\n" + "=" * 70)
            print("RUNNING " + s)
            print("=" * 70, flush=True)
            logf.write("\n===== " + s + " =====\n"); logf.flush()
            proc = subprocess.run(
                [sys.executable, os.path.join(HERE, s)], cwd=HERE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", env=env)
            print(proc.stdout, flush=True)
            logf.write(proc.stdout); logf.flush()
            if proc.returncode != 0:
                print("\n[FAILED] " + s + " exit " + str(proc.returncode))
                sys.exit(proc.returncode)
    print("\nALL EXPERIMENTS COMPLETED in {:.1f} s".format(time.time() - t0))
    print("Figures -> " + os.path.join(HERE, "figures"))
    print("Numbers -> " + os.path.join(HERE, "data"))


if __name__ == "__main__":
    main()
