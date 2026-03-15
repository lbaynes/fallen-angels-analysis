"""
build_panel.py — Assemble the analysis-ready monthly panel.

Merges:
    - Bond Returns by WRDS (monthly returns, spreads, liquidity, ratings)
    - Fallen angel event indicators
    - Control group indicators
    - Event-time variables

Output: data/analysis/monthly_panel.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from config import (
    RAW_DIR, INTERMEDIATE_DIR, ANALYSIS_DIR,
    EVENT_WINDOW_MONTHS, IG_HY_BOUNDARY,
    INDEX_ELIGIBLE_MIN_AMT,
)


def build_monthly_panel() -> pd.DataFrame:
    """
    Build the monthly bond-level panel for event study and regressions.

    Structure:
        Unit: bond (cusip) × month (date)
        Treatment: fallen_angel = 1 if bond experienced IG→HY transition
        Control: control_downgrade = 1 if bond was downgraded within IG to BBB/BBB-
        Event time: event_time = months relative to event month (0 = event month)
    """
    print("=== Building Monthly Analysis Panel ===\n")

    # ─── Load data ───
    print("Loading Bond Returns...")
    br = pd.read_parquet(RAW_DIR / "bond_returns.parquet")
    br["date"] = pd.to_datetime(br["date"])
    print(f"  {len(br):,} bond-month observations")

    print("Loading fallen angel events (monthly)...")
    fa = pd.read_parquet(INTERMEDIATE_DIR / "fallen_angel_events_monthly.parquet")
    fa["event_month"] = pd.to_datetime(fa["event_month"])
    print(f"  {len(fa):,} fallen angel events")

    print("Loading control downgrades...")
    ctrl = pd.read_parquet(INTERMEDIATE_DIR / "control_downgrades.parquet")
    ctrl["event_month"] = pd.to_datetime(ctrl["event_month"])
    print(f"  {len(ctrl):,} control events")

    # ─── Merge event indicators ───
    # Fallen angel flag
    fa_lookup = fa[["cusip", "event_month"]].drop_duplicates()
    fa_lookup["fallen_angel"] = 1

    # Control flag
    ctrl_lookup = ctrl[["cusip", "event_month"]].drop_duplicates()
    ctrl_lookup["control_downgrade"] = 1

    # Merge onto bond returns
    panel = br.copy()

    # For each bond, find its event month (if any)
    panel = panel.merge(
        fa_lookup[["cusip", "event_month", "fallen_angel"]],
        on="cusip", how="left"
    )
    # Also merge control events — use suffix to avoid collision
    panel = panel.merge(
        ctrl_lookup[["cusip", "event_month", "control_downgrade"]],
        on="cusip", how="left", suffixes=("", "_ctrl")
    )

    panel["fallen_angel"] = panel["fallen_angel"].fillna(0).astype(int)
    panel["control_downgrade"] = panel["control_downgrade"].fillna(0).astype(int)

    # ─── Compute event time ───
    # Months relative to event month
    panel["event_time"] = np.where(
        panel["fallen_angel"] == 1,
        ((panel["date"].dt.year - panel["event_month"].dt.year) * 12 +
         (panel["date"].dt.month - panel["event_month"].dt.month)),
        np.nan
    )
    # Same for controls
    panel["event_time_ctrl"] = np.where(
        panel["control_downgrade"] == 1,
        ((panel["date"].dt.year - panel["event_month_ctrl"].dt.year) * 12 +
         (panel["date"].dt.month - panel["event_month_ctrl"].dt.month)),
        np.nan
    )

    # ─── Filter to event windows ───
    pre, post = EVENT_WINDOW_MONTHS
    in_fa_window = (
        (panel["fallen_angel"] == 1) &
        (panel["event_time"] >= pre) &
        (panel["event_time"] <= post)
    )
    in_ctrl_window = (
        (panel["control_downgrade"] == 1) &
        (panel["event_time_ctrl"] >= pre) &
        (panel["event_time_ctrl"] <= post)
    )
    # Keep all fallen angels and controls in their windows,
    # plus unaffected bonds for comparison if needed
    panel["in_event_window"] = (in_fa_window | in_ctrl_window).astype(int)

    # ─── Construct additional variables ───

    # Post-downgrade indicator
    panel["post_downgrade"] = np.where(
        panel["fallen_angel"] == 1,
        (panel["event_time"] >= 0).astype(int),
        0
    )

    # Constraint proxy: index eligibility approximation
    # Bloomberg Agg requires IG + minimum issue size (~$300M)
    panel["index_eligible"] = np.where(
        panel["offering_amt"] >= INDEX_ELIGIBLE_MIN_AMT, 1, 0
    )

    # Issue size quartiles (within fallen angel sample)
    fa_mask = panel["fallen_angel"] == 1
    if fa_mask.sum() > 0:
        panel.loc[fa_mask, "size_quartile"] = pd.qcut(
            panel.loc[fa_mask, "offering_amt"],
            q=4, labels=[1, 2, 3, 4], duplicates="drop"
        )

    # Time to maturity bucket
    panel["tmt_bucket"] = pd.cut(
        panel["tmt"],
        bins=[0, 3, 5, 7, 10, 30, 100],
        labels=["0-3y", "3-5y", "5-7y", "7-10y", "10-30y", "30y+"],
        right=True
    )

    # Log volume (for regressions)
    panel["log_volume"] = np.log1p(panel["t_volume"].fillna(0))

    # Spread change (month-over-month within bond)
    panel = panel.sort_values(["cusip", "date"])
    panel["spread_change"] = panel.groupby("cusip")["t_yld_pt"].diff()
    panel["yield_change"] = panel.groupby("cusip")["yield"].diff()

    # ─── Summary ───
    print(f"\n--- Panel Summary ---")
    print(f"Total bond-month obs: {len(panel):,}")
    print(f"Fallen angel bonds: {panel.loc[panel['fallen_angel']==1, 'cusip'].nunique():,}")
    print(f"Control bonds: {panel.loc[panel['control_downgrade']==1, 'cusip'].nunique():,}")
    print(f"In event window: {panel['in_event_window'].sum():,}")

    fa_panel = panel[panel["fallen_angel"] == 1]
    print(f"\nFallen angel panel:")
    print(f"  Obs: {len(fa_panel):,}")
    print(f"  Event time range: [{fa_panel['event_time'].min():.0f}, {fa_panel['event_time'].max():.0f}]")
    print(f"  ret_eom coverage: {fa_panel['ret_eom'].notna().mean():.1%}")
    print(f"  t_yld_pt coverage: {fa_panel['t_yld_pt'].notna().mean():.1%}")

    return panel


def main():
    panel = build_monthly_panel()
    out_path = ANALYSIS_DIR / "monthly_panel.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"\nSaved panel to {out_path}")
    print(f"  → {len(panel):,} rows, {len(panel.columns)} columns")
    print("Done — panel construction complete.")


if __name__ == "__main__":
    main()
