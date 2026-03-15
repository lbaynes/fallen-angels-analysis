"""
06_trace_liquidity_pipeline.py — Pull TRACE trades and compute daily liquidity.

Execution order:
    1. Pull TRACE Clean Enhanced for fallen angel event windows (WRDS)
    2. Pull TRACE for control bonds
    3. Compute daily liquidity measures (bid-ask, Amihud, volume, sell share)

Requires: 02_identify_events.py to have been run.

NOTE: The TRACE pull can take 15-30 minutes depending on sample size.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

print("=" * 60)
print("STEP 1: Pull TRACE for event windows")
print("=" * 60)
from src.extract.pull_trace_liquidity import main as pull_trace
pull_trace()

print("\n" + "=" * 60)
print("STEP 2: Compute daily liquidity measures")
print("=" * 60)
from src.construct.liquidity_measures import main as compute_liquidity
compute_liquidity()

print("\n" + "=" * 60)
print("TRACE LIQUIDITY PIPELINE COMPLETE")
print("=" * 60)
print("""
Key outputs:
    data/raw/trace_fallen_angels.parquet
    data/raw/trace_controls.parquet
    data/intermediate/liquidity_daily_fa.parquet
    data/intermediate/liquidity_daily_ctrl.parquet

Next: Run 04_run_analysis.py to regenerate results with liquidity data.
""")
