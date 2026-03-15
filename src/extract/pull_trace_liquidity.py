"""
pull_trace_liquidity.py — Extract TRACE trades for event windows.

Uses the WRDS Clean Trace Enhanced file (wrdsapps.trace_enhanced_clean)
which has already been cleaned by WRDS. This avoids the error-prone
manual TRACE cleaning step.

Verified table: wrdsapps.trace_enhanced_clean (310M rows, 42 columns)
Key columns confirmed:
    cusip_id     — 9-digit CUSIP
    trd_exctn_dt — execution date
    rptd_pr      — price (% of par)
    entrd_vol_qt — face value quantity
    yld_pt       — yield (may be sparse)
    rpt_side_cd  — 'B' (buy from customer) / 'S' (sell to customer)
    cntra_mp_id  — 'C' (customer) / 'D' (dealer)
    trc_st       — trade status

Strategy:
    1. Load fallen angel event CUSIPs and dates
    2. For each event, pull TRACE trades in [-60, +120] trading days
    3. Also pull trades for control bonds in the same window
    4. Save as parquet for downstream liquidity measure construction

NOTE: This is a large query. The script pulls by event batches to manage memory.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from datetime import timedelta
from config import (
    RAW_DIR, INTERMEDIATE_DIR,
    EVENT_WINDOW_DAYS,
    TRACE_MIN_PRICE, TRACE_MAX_PRICE, TRACE_MIN_VOLUME,
)
from src.wrds_connection import get_connection, query, save_parquet


def pull_trace_for_cusips(conn, cusips: list, start_date: str,
                          end_date: str) -> pd.DataFrame:
    """
    Pull WRDS Clean Trace Enhanced for a list of CUSIPs and date range.

    Uses the pre-cleaned file so we skip manual TRACE cleaning.
    We still apply price/volume filters as a safety net.
    """
    if len(cusips) == 0:
        return pd.DataFrame()

    cusip_str = ",".join(f"'{c}'" for c in cusips)

    sql = f"""
        SELECT
            cusip_id,
            trd_exctn_dt,
            trd_exctn_tm,
            rptd_pr,
            entrd_vol_qt,
            yld_pt,
            rpt_side_cd,
            cntra_mp_id,
            trc_st,
            trdg_mkt_cd
        FROM wrdsapps.trace_enhanced_clean
        WHERE cusip_id IN ({cusip_str})
          AND trd_exctn_dt BETWEEN %(start)s AND %(end)s
          AND rptd_pr BETWEEN {TRACE_MIN_PRICE} AND {TRACE_MAX_PRICE}
          AND entrd_vol_qt >= {TRACE_MIN_VOLUME}
    """
    df = query(conn, sql, params={"start": start_date, "end": end_date})
    return df


def pull_trace_for_events(conn, events_df: pd.DataFrame,
                          cusip_col: str = "complete_cusip",
                          date_col: str = "event_date",
                          buffer_calendar_days: int = 200) -> pd.DataFrame:
    """
    Pull TRACE data for all event bonds within their event windows.

    The event window is EVENT_WINDOW_DAYS trading days, but we pull
    extra calendar days as buffer since trading days ≠ calendar days.

    Processes in batches of 50 events to avoid massive SQL IN clauses.
    """
    print(f"\nPulling TRACE for {len(events_df):,} events...")

    events = events_df.copy()
    events[date_col] = pd.to_datetime(events[date_col])

    # Compute calendar date range for each event
    pre_days = abs(EVENT_WINDOW_DAYS[0])
    post_days = EVENT_WINDOW_DAYS[1]
    # Convert trading days to approximate calendar days (× 1.5 buffer)
    cal_pre = int(pre_days * 1.5) + 30
    cal_post = int(post_days * 1.5) + 30

    # Overall date range
    overall_start = (events[date_col].min() - timedelta(days=cal_pre)).strftime("%Y-%m-%d")
    overall_end = (events[date_col].max() + timedelta(days=cal_post)).strftime("%Y-%m-%d")

    # Get unique CUSIPs
    cusips = events[cusip_col].dropna().unique().tolist()
    print(f"  Unique CUSIPs: {len(cusips):,}")
    print(f"  Date range: {overall_start} to {overall_end}")

    # Pull in batches
    batch_size = 100
    all_dfs = []
    for i in range(0, len(cusips), batch_size):
        batch = cusips[i:i + batch_size]
        print(f"  Batch {i // batch_size + 1}/{(len(cusips) - 1) // batch_size + 1} "
              f"({len(batch)} CUSIPs)...")
        df = pull_trace_for_cusips(conn, batch, overall_start, overall_end)
        if len(df) > 0:
            all_dfs.append(df)

    if all_dfs:
        result = pd.concat(all_dfs, ignore_index=True)
        print(f"  Total TRACE trades pulled: {len(result):,}")
        return result
    else:
        print("  WARNING: No TRACE trades found.")
        return pd.DataFrame()


def main():
    """
    Pull TRACE data for fallen angel events and control bonds.

    Requires: fallen_angel_events.py to have been run first.
    """
    conn = get_connection()

    # Load events
    try:
        fa_events = pd.read_parquet(INTERMEDIATE_DIR / "fallen_angel_events_fisd.parquet")
    except FileNotFoundError:
        print("ERROR: Run fallen_angel_events.py first to identify events.")
        return

    # Determine CUSIP column
    cusip_col = "complete_cusip" if "complete_cusip" in fa_events.columns else "cusip"

    # Pull for fallen angels
    print("\n=== Fallen Angel TRACE Data ===")
    fa_trace = pull_trace_for_events(
        conn, fa_events, cusip_col=cusip_col, date_col="event_date"
    )
    if len(fa_trace) > 0:
        save_parquet(fa_trace, str(RAW_DIR / "trace_fallen_angels.parquet"))

    # Pull for controls (if available)
    try:
        controls = pd.read_parquet(INTERMEDIATE_DIR / "control_downgrades.parquet")
        ctrl_cusip_col = "cusip" if "cusip" in controls.columns else cusip_col
        ctrl_date_col = "event_month" if "event_month" in controls.columns else "event_date"

        print("\n=== Control Bond TRACE Data ===")
        ctrl_trace = pull_trace_for_events(
            conn, controls, cusip_col=ctrl_cusip_col, date_col=ctrl_date_col
        )
        if len(ctrl_trace) > 0:
            save_parquet(ctrl_trace, str(RAW_DIR / "trace_controls.parquet"))
    except FileNotFoundError:
        print("\nNo control downgrades file found — skipping control TRACE pull.")

    conn.close()
    print("\nDone — TRACE extraction complete.")


if __name__ == "__main__":
    main()
