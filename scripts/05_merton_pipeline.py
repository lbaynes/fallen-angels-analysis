"""
05_merton_pipeline.py — Pull equity data, solve Merton, decompose spreads.

Execution order:
    1. Pull CRSP equity + Compustat for FA/control issuers (WRDS)
    2. Solve Merton model for each issuer-quarter
    3. Merge with bond panel and decompose spreads

Requires: 02_identify_events.py and 03_build_panel.py to have been run.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

print("=" * 60)
print("STEP 1: Pull CRSP + Compustat for target issuers")
print("=" * 60)
from src.extract.pull_crsp_targeted import main as pull_equity
pull_equity()

print("\n" + "=" * 60)
print("STEP 2: Solve Merton model")
print("=" * 60)
from src.construct.merton_model import main as solve_merton
solve_merton()

print("\n" + "=" * 60)
print("STEP 3: Decompose spreads")
print("=" * 60)
from src.analyze.merton_decomposition import main as decompose
decompose()

print("\n" + "=" * 60)
print("MERTON PIPELINE COMPLETE")
print("=" * 60)
print("""
Key outputs:
    data/intermediate/merton_spreads.parquet
    data/analysis/monthly_panel_merton.parquet
    output/figures/fig3_merton_decomposition.png
    output/figures/fig4_excess_spread.png
    output/tables/table5_merton_decomposition.csv
""")
