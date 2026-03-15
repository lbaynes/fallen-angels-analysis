"""
01_extract_all.py — Run all data extraction scripts in order.

Pipeline:
    1. Pull FISD bonds + ratings
    2. Pull Bond Returns by WRDS
    3. Pull FRED rates
    4. Pull bond-equity link tables
    (CRSP equity and Compustat deferred to after event identification)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.extract.pull_fisd import main as pull_fisd
from src.extract.pull_bond_returns import main as pull_bond_returns
from src.extract.pull_fred import main as pull_fred
from src.extract.pull_equity import main as pull_equity

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: FISD Bond Master + Ratings")
    print("=" * 60)
    pull_fisd()

    print("\n" + "=" * 60)
    print("STEP 2: Bond Returns by WRDS")
    print("=" * 60)
    pull_bond_returns()

    print("\n" + "=" * 60)
    print("STEP 3: FRED Treasury Yields + Macro")
    print("=" * 60)
    pull_fred()

    print("\n" + "=" * 60)
    print("STEP 4: Bond-Equity Link Tables")
    print("=" * 60)
    pull_equity()

    print("\n" + "=" * 60)
    print("ALL EXTRACTION COMPLETE")
    print("=" * 60)
    print("""
Next steps:
    1. Run scripts/02_identify_events.py to find fallen angel events
    2. Review event counts and verify they match expectations
    3. Run TRACE extraction for event windows
    4. Run CRSP/Compustat extraction for event issuers
""")
