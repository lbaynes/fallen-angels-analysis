"""
liquidity_measures.py — Construct daily liquidity measures from TRACE.

Computes for each bond-day:
    1. Bid-ask spread proxy (dealer sell price - dealer buy price)
    2. Amihud illiquidity ratio
    3. Trade count
    4. Total volume (face value)
    5. Turnover (volume / amount outstanding)
    6. Sell-side volume share (forced selling proxy)

Input:  data/raw/trace_fallen_angels.parquet (or trace_controls.parquet)
Output: data/intermediate/liquidity_daily.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from config import INTERMEDIATE_DIR, RAW_DIR


def compute_daily_liquidity(trace_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily bond-level liquidity measures from TRACE trades.

    Parameters
    ----------
    trace_df : DataFrame with columns from wrdsapps.trace_enhanced_clean:
        cusip_id, trd_exctn_dt, rptd_pr, entrd_vol_qt,
        rpt_side_cd ('B' = dealer buy from customer, 'S' = dealer sell to customer),
        cntra_mp_id ('C' = customer, 'D' = interdealer)

    Returns
    -------
    DataFrame with one row per (cusip_id, trd_exctn_dt)
    """
    print("Computing daily liquidity measures...")

    df = trace_df.copy()
    df["trd_exctn_dt"] = pd.to_datetime(df["trd_exctn_dt"])

    # Ensure numeric types
    df["rptd_pr"] = pd.to_numeric(df["rptd_pr"], errors="coerce")
    df["entrd_vol_qt"] = pd.to_numeric(df["entrd_vol_qt"], errors="coerce")

    # Precompute weighted price term for fast VWAP aggregation
    df["_px_vol"] = df["rptd_pr"] * df["entrd_vol_qt"]

    # Group by bond-day
    grouped = df.groupby(["cusip_id", "trd_exctn_dt"], sort=False)

    # ─── 1. Trade count and volume ───
    stats = grouped.agg(
        n_trades=("rptd_pr", "count"),
        total_volume=("entrd_vol_qt", "sum"),
        px_vol_sum=("_px_vol", "sum"),
        price_std=("rptd_pr", "std"),
        price_min=("rptd_pr", "min"),
        price_max=("rptd_pr", "max"),
    ).reset_index()
    stats["vwap"] = stats["px_vol_sum"] / stats["total_volume"]
    stats["price_range"] = stats["price_max"] - stats["price_min"]
    stats = stats.drop(columns=["px_vol_sum", "price_min", "price_max"])

    # ─── 2. Bid-ask spread proxy ───
    # Dealer buys from customers at bid; dealer sells to customers at ask
    # rpt_side_cd: 'B' = buy (dealer buys = customer sells → bid side)
    #              'S' = sell (dealer sells = customer buys → ask side)
    by_side = (
        df[df["rpt_side_cd"].isin(["B", "S"])]
        .groupby(["cusip_id", "trd_exctn_dt", "rpt_side_cd"], sort=False)
        .agg(
            side_px_vol=("_px_vol", "sum"),
            side_vol=("entrd_vol_qt", "sum"),
        )
        .reset_index()
    )
    by_side["side_vwap"] = by_side["side_px_vol"] / by_side["side_vol"]

    side_vwaps = (
        by_side.pivot_table(
            index=["cusip_id", "trd_exctn_dt"],
            columns="rpt_side_cd",
            values="side_vwap",
            aggfunc="first",
        )
        .rename(columns={"B": "bid_vwap", "S": "ask_vwap"})
        .reset_index()
    )
    stats = stats.merge(side_vwaps, on=["cusip_id", "trd_exctn_dt"], how="left")

    # Bid-ask spread in price points (as % of par)
    stats["ba_spread"] = stats["ask_vwap"] - stats["bid_vwap"]
    # Relative bid-ask spread (% of midpoint)
    stats["ba_spread_pct"] = stats["ba_spread"] / ((stats["ask_vwap"] + stats["bid_vwap"]) / 2) * 100
    stats.loc[stats["ba_spread_pct"] < 0, "ba_spread_pct"] = 0
    stats.loc[
        stats["ba_spread_pct"] > stats["ba_spread_pct"].quantile(0.99),
        "ba_spread_pct",
    ] = stats["ba_spread_pct"].quantile(0.99)

    # ─── 3. Sell-side volume share (forced selling proxy) ───
    # High sell-side share → customers are net selling → consistent with forced selling
    side_volumes = (
        by_side.pivot_table(
            index=["cusip_id", "trd_exctn_dt"],
            columns="rpt_side_cd",
            values="side_vol",
            aggfunc="first",
        )
        .rename(columns={"B": "customer_sell_volume", "S": "customer_buy_volume"})
        .reset_index()
    )
    stats = stats.merge(side_volumes, on=["cusip_id", "trd_exctn_dt"], how="left")
    stats["customer_sell_volume"] = stats["customer_sell_volume"].fillna(0.0)
    stats["customer_buy_volume"] = stats["customer_buy_volume"].fillna(0.0)
    side_total = stats["customer_sell_volume"] + stats["customer_buy_volume"]
    stats["sell_share"] = np.where(side_total > 0, stats["customer_sell_volume"] / side_total, np.nan)

    # ─── 4. Amihud illiquidity ───
    # |daily return| / daily dollar volume
    # We compute this at the bond-day level using VWAP changes
    stats = stats.sort_values(["cusip_id", "trd_exctn_dt"])
    stats["prev_vwap"] = stats.groupby("cusip_id")["vwap"].shift(1)
    stats["daily_return"] = (stats["vwap"] - stats["prev_vwap"]) / stats["prev_vwap"]
    stats["dollar_volume"] = stats["total_volume"] * stats["vwap"] / 100  # face × price/100
    stats["amihud"] = stats["daily_return"].abs() / stats["dollar_volume"]
    # Winsorize extreme Amihud values
    amihud_99 = stats["amihud"].quantile(0.99)
    stats["amihud"] = stats["amihud"].clip(upper=amihud_99)

    # ─── 5. Net order flow ───
    stats["net_order_flow"] = stats["customer_sell_volume"] - stats["customer_buy_volume"]

    print(f"  → {len(stats):,} bond-day observations")
    print(f"  → bid-ask spread coverage: {stats['ba_spread'].notna().mean():.1%}")
    print(f"  → Amihud coverage: {stats['amihud'].notna().mean():.1%}")

    return stats


def main():
    # Load TRACE data
    trace_path = RAW_DIR / "trace_fallen_angels.parquet"
    if not trace_path.exists():
        print("ERROR: Run pull_trace_liquidity.py first.")
        print("  Expected: data/raw/trace_fallen_angels.parquet")
        return

    trace = pd.read_parquet(trace_path)
    print(f"Loaded {len(trace):,} TRACE trades")

    liq = compute_daily_liquidity(trace)
    liq.to_parquet(INTERMEDIATE_DIR / "liquidity_daily_fa.parquet", index=False)
    print(f"Saved to {INTERMEDIATE_DIR / 'liquidity_daily_fa.parquet'}")

    # Also process controls if available
    ctrl_path = RAW_DIR / "trace_controls.parquet"
    if ctrl_path.exists():
        trace_ctrl = pd.read_parquet(ctrl_path)
        print(f"\nLoaded {len(trace_ctrl):,} control TRACE trades")
        liq_ctrl = compute_daily_liquidity(trace_ctrl)
        liq_ctrl.to_parquet(INTERMEDIATE_DIR / "liquidity_daily_ctrl.parquet", index=False)

    print("\nDone — liquidity measures complete.")


if __name__ == "__main__":
    main()
