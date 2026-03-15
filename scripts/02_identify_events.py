"""
02_identify_events.py — Identify fallen angel events and controls.

Requires: 01_extract_all.py to have been run first.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.construct.fallen_angel_events import main as identify_events

if __name__ == "__main__":
    identify_events()

    print("""
Next steps:
    1. Review event counts — expect 80-200 bond-level events
    2. Check event_date distribution by year
    3. Verify rating agency codes matched correctly
    4. Run scripts/03_pull_trace_and_equity.py
""")
