"""
04_run_analysis.py — Run event study and panel regressions.

Requires: 03_build_panel.py to have been run.

Produces:
    output/figures/fig1_event_study_cars.png
    output/figures/fig2_spread_levels.png
    output/tables/table1_summary_stats.csv
    output/tables/table2_car_horizons.csv
    output/tables/table3_regression_core.csv
    output/tables/table3_model_diagnostics.csv
    output/tables/table3_full_coefficients.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze.event_study import main as run_event_study
from src.analyze.panel_regressions import main as run_regressions

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: Event Study")
    print("=" * 60)
    run_event_study()

    print("\n" + "=" * 60)
    print("STEP 2: Panel Regressions")
    print("=" * 60)
    run_regressions()

    print("\n" + "=" * 60)
    print("ALL ANALYSIS COMPLETE")
    print("=" * 60)
    print("""
Output files:
    output/figures/fig1_event_study_cars.png    — Main event study
    output/figures/fig2_spread_levels.png       — Spread event study
    output/tables/table1_summary_stats.csv      — Summary statistics
    output/tables/table2_car_horizons.csv       — CARs at standard horizons
    output/tables/table3_regression_core.csv    — Key coefficients (main + robustness)
    output/tables/table3_model_diagnostics.csv  — N, R², FE, clustering metadata
    output/tables/table3_full_coefficients.csv  — Full coefficient dump for appendix

Share the terminal output and figures with me for interpretation.
""")
