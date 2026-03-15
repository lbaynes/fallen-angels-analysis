"""
merton_decomposition.py — Decompose fallen angel spread changes
into Merton-predicted (fundamentals) and excess (forced selling + liquidity).

Key output:
    - Figure 3: Observed vs Merton-predicted spread levels around event
    - Figure 4: Excess spread (= observed - Merton) around event
    - Table: Decomposition at key horizons

This is the core analytical contribution connecting the project to
FM405E Chapter VII (structural credit models).
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import (
    RAW_DIR, INTERMEDIATE_DIR, ANALYSIS_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_WINDOW_MONTHS,
    COLOR_TREATMENT, COLOR_FUNDAMENTAL, COLOR_EXCESS,
)


def merge_merton_with_panel() -> pd.DataFrame:
    """
    Merge Merton-implied spreads with the monthly bond panel.

    Linking chain: bond (cusip) → permno (via bondcrsp_link) → Merton spreads
    """
    print("Merging Merton spreads with bond panel...\n")

    panel = pd.read_parquet(ANALYSIS_DIR / "monthly_panel.parquet")
    merton = pd.read_parquet(INTERMEDIATE_DIR / "merton_spreads.parquet")
    bond_link = pd.read_parquet(RAW_DIR / "bondcrsp_link_targeted.parquet")

    panel["date"] = pd.to_datetime(panel["date"])

    # Link bonds to permnos
    # bond_link has: cusip, permno, link_startdt, link_enddt
    bond_link["link_startdt"] = pd.to_datetime(bond_link["link_startdt"])
    bond_link["link_enddt"] = pd.to_datetime(bond_link["link_enddt"])

    # For simplicity, take the most recent link for each cusip
    bl = (
        bond_link.sort_values("link_enddt", ascending=False)
        .drop_duplicates(subset="cusip", keep="first")
        [["cusip", "permno"]]
    )
    panel = panel.merge(bl, on="cusip", how="left")
    print(f"  Bonds with permno link: {panel['permno'].notna().sum():,} / {len(panel):,}")

    # Merge Merton spreads by permno and quarter
    panel["quarter"] = panel["date"].dt.to_period("Q")

    # Ensure merton quarter is Period type
    if not pd.api.types.is_period_dtype(merton["quarter"]):
        merton["quarter"] = pd.PeriodIndex(merton["quarter"], freq="Q")

    merton_cols = ["permno", "quarter", "merton_spread_bp", "dtd", "pd_q",
                   "leverage", "sigma_A", "credit_triangle_spread_bp"]
    merton_sub = merton[merton_cols].dropna(subset=["merton_spread_bp"])

    panel = panel.merge(merton_sub, on=["permno", "quarter"], how="left")

    n_merton = panel["merton_spread_bp"].notna().sum()
    print(f"  Observations with Merton spread: {n_merton:,} / {len(panel):,}")

    # Compute excess spread
    # observed spread is t_yld_pt (in yield points, i.e. percentage)
    # convert to bp for comparison
    panel["observed_spread_bp"] = panel["t_yld_pt"] * 100
    panel["excess_spread_bp"] = panel["observed_spread_bp"] - panel["merton_spread_bp"]

    return panel


def plot_decomposition(panel: pd.DataFrame, save_path: str = None):
    """
    Figure 3: Observed vs Merton-predicted spread levels around event.
    The gap between the two lines is the non-fundamental component.
    """
    pre, post = EVENT_WINDOW_MONTHS
    fa = panel[
        (panel["fallen_angel"] == 1) &
        panel["event_time"].notna() &
        panel["observed_spread_bp"].notna() &
        panel["merton_spread_bp"].notna()
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for col, label, color, ls, lw in [
        ("observed_spread_bp", "Observed spread", COLOR_TREATMENT, "-", 2.5),
        ("merton_spread_bp", "Merton-implied spread", COLOR_FUNDAMENTAL, "--", 2),
    ]:
        avg = (
            fa.groupby("event_time")
            .agg(
                mean_spread=(col, "mean"),
                se_spread=(col, "sem"),
                n=(col, "count"),
            )
            .reset_index()
        )
        avg = avg[(avg["event_time"] >= pre) & (avg["event_time"] <= post)]

        ax.plot(avg["event_time"], avg["mean_spread"], color=color,
                linewidth=lw, linestyle=ls, label=label, zorder=3)
        ax.fill_between(
            avg["event_time"],
            avg["mean_spread"] - 1.96 * avg["se_spread"],
            avg["mean_spread"] + 1.96 * avg["se_spread"],
            alpha=0.12, color=color
        )

    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Months relative to downgrade", fontsize=12)
    ax.set_ylabel("Credit spread (bp)", fontsize=12)
    ax.set_title("Observed vs Merton-implied spreads: fallen angels",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


def plot_excess_spread(panel: pd.DataFrame, save_path: str = None):
    """
    Figure 4: Excess spread (non-fundamental component) around event.
    A spike at t=0 that partially reverts = forced selling evidence.
    """
    pre, post = EVENT_WINDOW_MONTHS
    fa = panel[
        (panel["fallen_angel"] == 1) &
        panel["event_time"].notna() &
        panel["excess_spread_bp"].notna()
    ]

    avg = (
        fa.groupby("event_time")
        .agg(
            mean_excess=("excess_spread_bp", "mean"),
            se_excess=("excess_spread_bp", "sem"),
            n=("excess_spread_bp", "count"),
        )
        .reset_index()
    )
    avg = avg[(avg["event_time"] >= pre) & (avg["event_time"] <= post)]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(avg["event_time"], avg["mean_excess"], color=COLOR_EXCESS,
            linewidth=2.5, zorder=3, label="Excess spread (observed − Merton)")
    ax.fill_between(
        avg["event_time"],
        avg["mean_excess"] - 1.96 * avg["se_excess"],
        avg["mean_excess"] + 1.96 * avg["se_excess"],
        alpha=0.15, color=COLOR_EXCESS
    )

    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7, label="Downgrade month")
    ax.axhline(y=0, color="gray", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Months relative to downgrade", fontsize=12)
    ax.set_ylabel("Excess spread (bp)", fontsize=12)
    ax.set_title("Non-fundamental spread component around fallen angel downgrades",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


def decomposition_table(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Table: Decomposition at key event-time horizons.
    Shows how much of the total spread is explained by Merton (fundamentals)
    vs excess (non-fundamental).
    """
    fa = panel[
        (panel["fallen_angel"] == 1) &
        panel["event_time"].notna() &
        panel["observed_spread_bp"].notna() &
        panel["merton_spread_bp"].notna()
    ]

    horizons = [-6, -3, -1, 0, 1, 3, 6, 12]
    rows = []
    for t in horizons:
        sub = fa[fa["event_time"] == t]
        if len(sub) < 10:
            continue
        rows.append({
            "event_time": t,
            "n_obs": len(sub),
            "observed_spread_bp": sub["observed_spread_bp"].mean(),
            "merton_spread_bp": sub["merton_spread_bp"].mean(),
            "excess_spread_bp": sub["excess_spread_bp"].mean(),
            "pct_fundamental": (sub["merton_spread_bp"].mean() /
                               sub["observed_spread_bp"].mean() * 100)
                              if sub["observed_spread_bp"].mean() > 0 else np.nan,
            "dtd": sub["dtd"].mean(),
            "pd_q": sub["pd_q"].mean(),
        })

    return pd.DataFrame(rows)


def main():
    print("=== Merton Decomposition Analysis ===\n")

    # Merge Merton with panel
    panel = merge_merton_with_panel()

    fa_merton = panel[
        (panel["fallen_angel"] == 1) & panel["merton_spread_bp"].notna()
    ]
    print(f"\nFallen angel obs with Merton data: {len(fa_merton):,}")

    if len(fa_merton) < 100:
        print("WARNING: Very few observations with Merton data.")
        print("This may be due to limited CRSP-bond linking coverage.")
        print("Proceeding with available data...\n")

    if len(fa_merton) == 0:
        print("ERROR: No Merton data for fallen angels. Cannot decompose.")
        return

    # Figure 3: Decomposition
    print("Generating Figure 3: Spread decomposition...")
    plot_decomposition(
        panel,
        save_path=str(FIGURES_DIR / "fig3_merton_decomposition.png")
    )

    # Figure 4: Excess spread
    print("Generating Figure 4: Excess spread...")
    plot_excess_spread(
        panel,
        save_path=str(FIGURES_DIR / "fig4_excess_spread.png")
    )

    # Table: Decomposition
    print("\nDecomposition table:")
    decomp = decomposition_table(panel)
    if len(decomp) > 0:
        print(decomp.to_string(index=False, float_format="%.1f"))
        decomp.to_csv(TABLES_DIR / "table5_merton_decomposition.csv", index=False)
        print(f"\n  Saved: {TABLES_DIR / 'table5_merton_decomposition.csv'}")

        # Key result: what fraction of the spread at t=0 is fundamental?
        t0 = decomp[decomp["event_time"] == 0]
        if len(t0) > 0:
            print(f"\n  *** KEY RESULT ***")
            print(f"  At downgrade month:")
            print(f"    Observed spread:  {t0['observed_spread_bp'].values[0]:.0f} bp")
            print(f"    Merton spread:    {t0['merton_spread_bp'].values[0]:.0f} bp")
            print(f"    Excess spread:    {t0['excess_spread_bp'].values[0]:.0f} bp")
            print(f"    % fundamental:    {t0['pct_fundamental'].values[0]:.1f}%")
    else:
        print("  No decomposition data available at standard horizons.")

    # Save enriched panel
    panel.to_parquet(ANALYSIS_DIR / "monthly_panel_merton.parquet", index=False)
    print(f"\nSaved enriched panel to {ANALYSIS_DIR / 'monthly_panel_merton.parquet'}")
    print("Done — Merton decomposition complete.")


if __name__ == "__main__":
    main()
