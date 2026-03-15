"""
07_liquidity_analysis.py — Run the daily liquidity event study.

Requires: 06_trace_liquidity_pipeline.py and 02_identify_events.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze.liquidity_event_study import main as run_liquidity

if __name__ == "__main__":
    run_liquidity()
