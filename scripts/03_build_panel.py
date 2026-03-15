"""
build_panel.py — Assemble analysis-ready monthly panel (v2).

Fixes from v1:
    1. Filters out bonds with < 1 year remaining maturity at event
    2. Filters individual obs with < 1 year remaining maturity
    3. Adds spread level in bp for event study

Output: data/analysis/monthly_panel.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from config import (
    RAW_DIR, INTERMEDIATE_DIR, ANALYSIS_DIR,
    EVENT_WINDOW_MONTHS, IG_HY_BOUNDARY,
    INDEX_ELIGIBLE_MIN_AMT, MIN_REMAINING_MATURITY_YEARS,
)


def build_monthly_panel() -> pd.DataFrame:
    print("=== Building Monthly Analysis Panel (v2 — with maturity filter) ===\n")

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

    # ─── FIX 1: Filter to bonds with sufficient maturity at event ───
    fa_tmt = br[["cusip", "date", "tmt"]].merge(
        fa[["cusip", "event_month"]],
        left_on=["cusip", "date"],
        right_on=["cusip", "event_month"],
        how="inner"
    )
    fa_sufficient = fa_tmt[fa_tmt["tmt"] >= MIN_REMAINING_MATURITY_YEARS]["cusip"].unique()
    fa_filtered = fa[fa["cusip"].isin(fa_sufficient)]
    print(f"\n  FA with tmt >= {MIN_REMAINING_MATURITY_YEARS}y at event: "
          f"{len(fa_filtered):,} / {len(fa):,}")

    ctrl_tmt = br[["cusip", "date", "tmt"]].merge(
        ctrl[["cusip", "event_month"]],
        left_on=["cusip", "date"],
        right_on=["cusip", "event_month"],
        how="inner"
    )
    ctrl_sufficient = ctrl_tmt[ctrl_tmt["tmt"] >= MIN_REMAINING_MATURITY_YEARS]["cusip"].unique()
    ctrl_filtered = ctrl[ctrl["cusip"].isin(ctrl_sufficient)]
    print(f"  Ctrl with tmt >= {MIN_REMAINING_MATURITY_YEARS}y at event: "
          f"{len(ctrl_filtered):,} / {len(ctrl):,}")

    # ─── Merge event indicators ───
    fa_lookup = fa_filtered[["cusip", "event_month"]].drop_duplicates()
    fa_lookup["fallen_angel"] = 1

    ctrl_lookup = ctrl_filtered[["cusip", "event_month"]].drop_duplicates()
    ctrl_lookup["control_downgrade"] = 1

    panel = br.copy()
    panel = panel.merge(
        fa_lookup[["cusip", "event_month", "fallen_angel"]],
        on="cusip", how="left"
    )
    panel = panel.merge(
        ctrl_lookup[["cusip", "event_month", "control_downgrade"]],
        on="cusip", how="left", suffixes=("", "_ctrl")
    )
    panel["fallen_angel"] = panel["fallen_angel"].fillna(0).astype(int)
    panel["control_downgrade"] = panel["control_downgrade"].fillna(0).astype(int)

    # ─── Compute event time ───
    panel["event_time"] = np.where(
        panel["fallen_angel"] == 1,
        ((panel["date"].dt.year - panel["event_month"].dt.year) * 12 +
         (panel["date"].dt.month - panel["event_month"].dt.month)),
        np.nan
    )
    panel["event_time_ctrl"] = np.where(
        panel["control_downgrade"] == 1,
        ((panel["date"].dt.year - panel["event_month_ctrl"].dt.year) * 12 +
         (panel["date"].dt.month - panel["event_month_ctrl"].dt.month)),
        np.nan
    )

    # ─── FIX 2: Drop individual obs with tmt < 1 year ───
    fa_mask = panel["fallen_angel"] == 1
    panel.loc[fa_mask & (panel["tmt"] < MIN_REMAINING_MATURITY_YEARS), "fallen_angel"] = 0
    ctrl_mask = panel["control_downgrade"] == 1
    panel.loc[ctrl_mask & (panel["tmt"] < MIN_REMAINING_MATURITY_YEARS), "control_downgrade"] = 0

    # ─── Event window flag ───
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
    panel["in_event_window"] = (in_fa_window | in_ctrl_window).astype(int)

    # ─── Construct variables ───
    panel["post_downgrade"] = np.where(
        panel["fallen_angel"] == 1,
        (panel["event_time"] >= 0).astype(int), 0
    )
    panel["index_eligible"] = np.where(
        panel["offering_amt"] >= INDEX_ELIGIBLE_MIN_AMT, 1, 0
    )
    fa_mask = panel["fallen_angel"] == 1
    if fa_mask.sum() > 0:
        panel.loc[fa_mask, "size_quartile"] = pd.qcut(
            panel.loc[fa_mask, "offering_amt"],
            q=4, labels=[1, 2, 3, 4], duplicates="drop"
        )
    panel["tmt_bucket"] = pd.cut(
        panel["tmt"], bins=[0, 3, 5, 7, 10, 30, 100],
        labels=["0-3y", "3-5y", "5-7y", "7-10y", "10-30y", "30y+"], right=True
    )
    panel["log_volume"] = np.log1p(panel["t_volume"].fillna(0))

    panel = panel.sort_values(["cusip", "date"])
    panel["spread_change"] = panel.groupby("cusip")["t_yld_pt"].diff()
    panel["yield_change"] = panel.groupby("cusip")["yield"].diff()
    panel["spread_level_bp"] = panel["t_yld_pt"] * 100

    # ─── Summary ───
    print(f"\n--- Panel Summary (v2) ---")
    print(f"Total bond-month obs: {len(panel):,}")
    fa_n = panel.loc[panel['fallen_angel'] == 1, 'cusip'].nunique()
    ctrl_n = panel.loc[panel['control_downgrade'] == 1, 'cusip'].nunique()
    print(f"Fallen angel bonds (tmt >= {MIN_REMAINING_MATURITY_YEARS}y): {fa_n:,}")
    print(f"Control bonds (tmt >= {MIN_REMAINING_MATURITY_YEARS}y): {ctrl_n:,}")
    print(f"In event window: {panel['in_event_window'].sum():,}")

    for label, mask_col in [("Fallen angel", "fallen_angel"), ("Control", "control_downgrade")]:
        sub = panel[panel[mask_col] == 1]
        if len(sub) > 0:
            print(f"\n{label} panel (filtered):")
            print(f"  Obs: {len(sub):,}")
            print(f"  tmt — mean: {sub['tmt'].mean():.1f}, median: {sub['tmt'].median():.1f}")
            print(f"  duration — mean: {sub['duration'].mean():.1f}, "
                  f"median: {sub['duration'].median():.1f}")
            print(f"  ret_eom coverage: {sub['ret_eom'].notna().mean():.1%}")

    return panel


def main():
    panel = build_monthly_panel()
    out_path = ANALYSIS_DIR / "monthly_panel.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"\nSaved panel to {out_path}")
    print(f"  → {len(panel):,} rows, {len(panel.columns)} columns")
    print("Done — panel construction complete (v2).")


if __name__ == "__main__":
    main()
