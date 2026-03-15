"""
liquidity_event_study.py — Daily liquidity measures around fallen angel events.

Produces Figure 5: A 3-panel figure showing:
    (a) Bid-ask spread
    (b) Trading volume
    (c) Sell-side volume share (forced selling proxy)

all plotted in daily event time around the downgrade date.

Requires:
    data/intermediate/liquidity_daily_fa.parquet
    data/intermediate/liquidity_daily_ctrl.parquet
    data/intermediate/fallen_angel_events_fisd.parquet
    data/intermediate/control_downgrades.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import (
    INTERMEDIATE_DIR, FIGURES_DIR, TABLES_DIR,
    COLOR_TREATMENT, COLOR_CONTROL,
)


def assign_event_time_daily(liq_df: pd.DataFrame,
                             events_df: pd.DataFrame,
                             cusip_col_liq: str = "cusip_id",
                             cusip_col_evt: str = "cusip",
                             date_col_evt: str = "event_month") -> pd.DataFrame:
    """
    Assign daily event time to each liquidity observation.

    For FISD events we have exact dates; for monthly events
    we use the first of the month as the event date.
    """
    liq = liq_df.copy()
    liq["trd_exctn_dt"] = pd.to_datetime(liq["trd_exctn_dt"])

    events = events_df[[cusip_col_evt, date_col_evt]].copy()
    events[date_col_evt] = pd.to_datetime(events[date_col_evt])
    events = events.rename(columns={cusip_col_evt: "cusip_merge", date_col_evt: "event_date"})

    # Merge events onto liquidity data
    liq = liq.merge(
        events,
        left_on=cusip_col_liq,
        right_on="cusip_merge",
        how="inner"
    )

    # Event time in calendar days
    liq["event_day"] = (liq["trd_exctn_dt"] - liq["event_date"]).dt.days

    return liq


def compute_daily_averages(liq_with_et: pd.DataFrame,
                            day_range: tuple = (-60, 60)) -> pd.DataFrame:
    """
    Compute cross-sectional average of liquidity measures by event day.
    """
    df = liq_with_et[
        (liq_with_et["event_day"] >= day_range[0]) &
        (liq_with_et["event_day"] <= day_range[1])
    ].copy()

    avg = df.groupby("event_day").agg(
        mean_ba_spread=("ba_spread_pct", "mean"),
        se_ba_spread=("ba_spread_pct", lambda x: x.std() / np.sqrt(max(len(x.dropna()), 1))),
        mean_volume=("total_volume", "mean"),
        mean_log_volume=("total_volume", lambda x: np.log1p(x).mean()),
        mean_n_trades=("n_trades", "mean"),
        mean_sell_share=("sell_share", "mean"),
        se_sell_share=("sell_share", lambda x: x.std() / np.sqrt(max(len(x.dropna()), 1))),
        mean_amihud=("amihud", "mean"),
        n_bonds=("n_trades", "count"),
    ).reset_index()

    return avg


def plot_liquidity_event_study(fa_avg: pd.DataFrame,
                                ctrl_avg: pd.DataFrame = None,
                                save_path: str = None):
    """
    Figure 5: Three-panel daily liquidity event study.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # ─── Panel (a): Bid-ask spread ───
    ax = axes[0]
    ax.plot(fa_avg["event_day"], fa_avg["mean_ba_spread"],
            color=COLOR_TREATMENT, linewidth=1.5, label="Fallen angels")
    if ctrl_avg is not None:
        ax.plot(ctrl_avg["event_day"], ctrl_avg["mean_ba_spread"],
                color=COLOR_CONTROL, linewidth=1.5, linestyle="--",
                label="Within-IG downgrades")
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7)
    ax.set_ylabel("Bid-ask spread (%)", fontsize=11)
    ax.set_title("(a) Bid-ask spread", fontsize=12, fontweight="bold", loc="left")
    ax.legend(fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)

    # ─── Panel (b): Trading volume ───
    ax = axes[1]
    # Use log scale for volume
    ax.plot(fa_avg["event_day"], fa_avg["mean_volume"] / 1e6,
            color=COLOR_TREATMENT, linewidth=1.5, label="Fallen angels")
    if ctrl_avg is not None:
        ax.plot(ctrl_avg["event_day"], ctrl_avg["mean_volume"] / 1e6,
                color=COLOR_CONTROL, linewidth=1.5, linestyle="--",
                label="Within-IG downgrades")
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7)
    ax.set_ylabel("Avg daily volume ($M face)", fontsize=11)
    ax.set_title("(b) Trading volume", fontsize=12, fontweight="bold", loc="left")
    ax.legend(fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)

    # ─── Panel (c): Sell-side volume share ───
    ax = axes[2]
    ax.plot(fa_avg["event_day"], fa_avg["mean_sell_share"],
            color=COLOR_TREATMENT, linewidth=1.5, label="Fallen angels")
    ax.fill_between(
        fa_avg["event_day"],
        fa_avg["mean_sell_share"] - 1.96 * fa_avg["se_sell_share"],
        fa_avg["mean_sell_share"] + 1.96 * fa_avg["se_sell_share"],
        alpha=0.15, color=COLOR_TREATMENT
    )
    if ctrl_avg is not None:
        ax.plot(ctrl_avg["event_day"], ctrl_avg["mean_sell_share"],
                color=COLOR_CONTROL, linewidth=1.5, linestyle="--",
                label="Within-IG downgrades")
    ax.axhline(y=0.5, color="gray", linewidth=0.8, alpha=0.5, linestyle="-")
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7)
    ax.set_ylabel("Customer sell share", fontsize=11)
    ax.set_xlabel("Trading days relative to downgrade", fontsize=11)
    ax.set_title("(c) Sell-side volume share (forced selling proxy)",
                 fontsize=12, fontweight="bold", loc="left")
    ax.legend(fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.35, 0.65)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


def liquidity_summary_table(fa_avg: pd.DataFrame,
                             ctrl_avg: pd.DataFrame = None) -> pd.DataFrame:
    """
    Table 6: Liquidity measures at key event-day horizons.
    """
    windows = [(-30, -11), (-10, -1), (0, 0), (1, 10), (11, 30)]
    rows = []

    for start, end in windows:
        label = f"[{start:+d}, {end:+d}]"
        fa_w = fa_avg[(fa_avg["event_day"] >= start) & (fa_avg["event_day"] <= end)]

        row = {
            "window": label,
            "fa_ba_spread": fa_w["mean_ba_spread"].mean(),
            "fa_volume_M": fa_w["mean_volume"].mean() / 1e6,
            "fa_n_trades": fa_w["mean_n_trades"].mean(),
            "fa_sell_share": fa_w["mean_sell_share"].mean(),
            "fa_amihud": fa_w["mean_amihud"].mean(),
        }

        if ctrl_avg is not None:
            ct_w = ctrl_avg[(ctrl_avg["event_day"] >= start) & (ctrl_avg["event_day"] <= end)]
            row["ctrl_ba_spread"] = ct_w["mean_ba_spread"].mean()
            row["ctrl_volume_M"] = ct_w["mean_volume"].mean() / 1e6
            row["ctrl_sell_share"] = ct_w["mean_sell_share"].mean()

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=== Daily Liquidity Event Study ===\n")

    # Load liquidity measures
    fa_liq = pd.read_parquet(INTERMEDIATE_DIR / "liquidity_daily_fa.parquet")
    print(f"Fallen angel liquidity: {len(fa_liq):,} bond-days")

    # Load events — use FISD events for exact dates
    try:
        fa_events = pd.read_parquet(INTERMEDIATE_DIR / "fallen_angel_events_fisd.parquet")
        evt_date_col = "event_date"
        evt_cusip_col = "complete_cusip" if "complete_cusip" in fa_events.columns else "cusip"
        print(f"Using FISD exact event dates ({len(fa_events):,} events)")
    except FileNotFoundError:
        fa_events = pd.read_parquet(INTERMEDIATE_DIR / "fallen_angel_events_monthly.parquet")
        evt_date_col = "event_month"
        evt_cusip_col = "cusip"
        print(f"Using monthly event dates ({len(fa_events):,} events)")

    # Assign event time
    print("\nAssigning daily event time to fallen angel trades...")
    fa_et = assign_event_time_daily(
        fa_liq, fa_events,
        cusip_col_liq="cusip_id", cusip_col_evt=evt_cusip_col, date_col_evt=evt_date_col
    )
    print(f"  Matched: {len(fa_et):,} bond-day-event observations")

    # Compute daily averages
    fa_avg = compute_daily_averages(fa_et, day_range=(-60, 60))
    print(f"  Event days with data: {len(fa_avg):,}")

    # Controls
    ctrl_avg = None
    ctrl_path = INTERMEDIATE_DIR / "liquidity_daily_ctrl.parquet"
    if ctrl_path.exists():
        ctrl_liq = pd.read_parquet(ctrl_path)
        print(f"\nControl liquidity: {len(ctrl_liq):,} bond-days")

        ctrl_events = pd.read_parquet(INTERMEDIATE_DIR / "control_downgrades.parquet")
        ctrl_et = assign_event_time_daily(
            ctrl_liq, ctrl_events,
            cusip_col_liq="cusip_id", cusip_col_evt="cusip",
            date_col_evt="event_month"
        )
        print(f"  Matched: {len(ctrl_et):,}")
        ctrl_avg = compute_daily_averages(ctrl_et, day_range=(-60, 60))

    # ─── Figure 5: Three-panel liquidity ───
    print("\nGenerating Figure 5: Daily liquidity event study...")
    plot_liquidity_event_study(
        fa_avg, ctrl_avg,
        save_path=str(FIGURES_DIR / "fig5_daily_liquidity.png")
    )

    # ─── Table 6: Liquidity summary ───
    print("\nLiquidity summary table:")
    liq_table = liquidity_summary_table(fa_avg, ctrl_avg)
    print(liq_table.to_string(index=False, float_format="%.4f"))
    liq_table.to_csv(TABLES_DIR / "table6_liquidity_measures.csv", index=False)
    print(f"\n  Saved: {TABLES_DIR / 'table6_liquidity_measures.csv'}")

    # ─── Key stats ───
    print("\n  *** KEY LIQUIDITY RESULTS ***")
    pre = fa_avg[(fa_avg["event_day"] >= -30) & (fa_avg["event_day"] <= -1)]
    post = fa_avg[(fa_avg["event_day"] >= 0) & (fa_avg["event_day"] <= 30)]
    event = fa_avg[fa_avg["event_day"] == 0]

    if len(pre) > 0 and len(post) > 0:
        print(f"  Pre-event avg sell share:  {pre['mean_sell_share'].mean():.3f}")
        print(f"  Post-event avg sell share: {post['mean_sell_share'].mean():.3f}")
        if len(event) > 0:
            print(f"  Event day sell share:      {event['mean_sell_share'].values[0]:.3f}")

        print(f"  Pre-event avg bid-ask:     {pre['mean_ba_spread'].mean():.3f}%")
        print(f"  Post-event avg bid-ask:    {post['mean_ba_spread'].mean():.3f}%")

        print(f"  Pre-event avg volume:      ${pre['mean_volume'].mean()/1e6:.1f}M")
        print(f"  Post-event avg volume:     ${post['mean_volume'].mean()/1e6:.1f}M")

    print("\nDone — daily liquidity event study complete.")


if __name__ == "__main__":
    main()
