"""
event_study.py — Compute cumulative abnormal returns around fallen angel events.

Methods:
    1. Raw CARs: cumulate ret_eom around event time
    2. Adjusted CARs: subtract matched-maturity Treasury return
    3. Comparison: fallen angels vs controls

Output: figures and summary tables
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import (
    ANALYSIS_DIR, FIGURES_DIR, TABLES_DIR,
    COLOR_TREATMENT, COLOR_CONTROL, COLOR_EXCESS,
    EVENT_WINDOW_MONTHS,
)


def compute_cars(panel: pd.DataFrame, group_col: str,
                 event_time_col: str, return_col: str = "ret_eom") -> pd.DataFrame:
    """
    Compute average CARs by event time for a group of bonds.

    Returns DataFrame with columns:
        event_time, mean_return, car, n_bonds, se_return
    """
    # Filter to bonds with the group flag and valid event time
    df = panel[(panel[group_col] == 1) & panel[event_time_col].notna()].copy()
    df = df[df[return_col].notna()]

    # Average return at each event time
    avg = (
        df.groupby(event_time_col)
        .agg(
            mean_return=(return_col, "mean"),
            median_return=(return_col, "median"),
            se_return=(return_col, "sem"),
            n_bonds=(return_col, "count"),
        )
        .reset_index()
        .rename(columns={event_time_col: "event_time"})
        .sort_values("event_time")
    )

    # Cumulative abnormal return (sum of average returns from t=0)
    avg["car"] = avg["mean_return"].cumsum()

    # CAR starting from event month (set pre-event CAR = 0 at t=-1)
    # Re-base so CAR = 0 at t = -1
    if -1 in avg["event_time"].values:
        car_at_minus1 = avg.loc[avg["event_time"] == -1, "car"].values[0]
        avg["car"] = avg["car"] - car_at_minus1
    elif 0 in avg["event_time"].values:
        car_at_0 = avg.loc[avg["event_time"] == 0, "car"].values[0]
        avg["car"] = avg["car"] - car_at_0 + avg.loc[avg["event_time"] == 0, "mean_return"].values[0]

    return avg


def plot_event_study(fa_cars: pd.DataFrame, ctrl_cars: pd.DataFrame = None,
                     title: str = "Cumulative abnormal returns around downgrade",
                     save_path: str = None):
    """
    Plot event study figure with fallen angels and optional controls.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    pre, post = EVENT_WINDOW_MONTHS

    # Fallen angels
    fa = fa_cars[(fa_cars["event_time"] >= pre) & (fa_cars["event_time"] <= post)]
    ax.plot(fa["event_time"], fa["car"] * 100, color=COLOR_TREATMENT,
            linewidth=2, label="Fallen angels", zorder=3)
    ax.fill_between(
        fa["event_time"],
        (fa["car"] - 1.96 * fa["se_return"].cumsum()) * 100,
        (fa["car"] + 1.96 * fa["se_return"].cumsum()) * 100,
        alpha=0.15, color=COLOR_TREATMENT
    )

    # Controls
    if ctrl_cars is not None:
        ct = ctrl_cars[(ctrl_cars["event_time"] >= pre) & (ctrl_cars["event_time"] <= post)]
        ax.plot(ct["event_time"], ct["car"] * 100, color=COLOR_CONTROL,
                linewidth=2, linestyle="--", label="Within-IG downgrades", zorder=2)

    # Event line
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7, label="Downgrade month")
    ax.axhline(y=0, color="gray", linewidth=0.5, alpha=0.5)

    ax.set_xlabel("Months relative to downgrade", fontsize=12)
    ax.set_ylabel("Cumulative abnormal return (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, frameon=True, loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")

    plt.close()


def compute_car_table(fa_cars: pd.DataFrame, ctrl_cars: pd.DataFrame = None) -> pd.DataFrame:
    """
    Compute CAR at standard horizons for the results table.
    """
    horizons = [(-1, 1), (-3, 3), (-6, 6), (0, 3), (0, 6), (0, 12)]
    rows = []

    for start, end in horizons:
        window_label = f"[{start:+d}, {end:+d}]"

        # Fallen angel CAR
        fa_window = fa_cars[(fa_cars["event_time"] >= start) & (fa_cars["event_time"] <= end)]
        if len(fa_window) > 0:
            fa_car = fa_window["mean_return"].sum()
            fa_n = fa_window["n_bonds"].mean()
            # t-stat using sum of squared SEs
            fa_se = np.sqrt((fa_window["se_return"] ** 2).sum())
            fa_t = fa_car / fa_se if fa_se > 0 else np.nan
        else:
            fa_car, fa_n, fa_t = np.nan, 0, np.nan

        row = {
            "window": window_label,
            "fa_car_pct": fa_car * 100,
            "fa_t_stat": fa_t,
            "fa_n_bonds": fa_n,
        }

        # Control CAR
        if ctrl_cars is not None:
            ct_window = ctrl_cars[(ctrl_cars["event_time"] >= start) & (ctrl_cars["event_time"] <= end)]
            if len(ct_window) > 0:
                ct_car = ct_window["mean_return"].sum()
                ct_se = np.sqrt((ct_window["se_return"] ** 2).sum())
                ct_t = ct_car / ct_se if ct_se > 0 else np.nan
                row["ctrl_car_pct"] = ct_car * 100
                row["ctrl_t_stat"] = ct_t
                row["diff_pct"] = (fa_car - ct_car) * 100
            else:
                row["ctrl_car_pct"] = np.nan
                row["ctrl_t_stat"] = np.nan
                row["diff_pct"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def plot_spread_levels(panel: pd.DataFrame, save_path: str = None):
    """
    Plot average yield spread level (bp) by event time.
    This is more intuitive than cumulating spread changes.
    Shows the spread widening directly.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    pre, post = EVENT_WINDOW_MONTHS

    for label, group_col, et_col, color, ls in [
        ("Fallen angels", "fallen_angel", "event_time", COLOR_TREATMENT, "-"),
        ("Within-IG downgrades", "control_downgrade", "event_time_ctrl", COLOR_CONTROL, "--"),
    ]:
        df = panel[(panel[group_col] == 1) & panel[et_col].notna()
                    & panel["t_yld_pt"].notna()].copy()
        avg = (
            df.groupby(et_col)
            .agg(
                mean_spread=("t_yld_pt", "mean"),
                se_spread=("t_yld_pt", "sem"),
                n=("t_yld_pt", "count"),
            )
            .reset_index()
            .rename(columns={et_col: "event_time"})
        )
        avg = avg[(avg["event_time"] >= pre) & (avg["event_time"] <= post)]

        # Convert to basis points (* 100)
        ax.plot(avg["event_time"], avg["mean_spread"] * 100, color=color,
                linewidth=2, linestyle=ls, label=label, zorder=3)
        ax.fill_between(
            avg["event_time"],
            (avg["mean_spread"] - 1.96 * avg["se_spread"]) * 100,
            (avg["mean_spread"] + 1.96 * avg["se_spread"]) * 100,
            alpha=0.12, color=color
        )

    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.7, label="Downgrade month")
    ax.set_xlabel("Months relative to downgrade", fontsize=12)
    ax.set_ylabel("Average yield spread (bp)", fontsize=12)
    ax.set_title("Yield spreads around fallen angel downgrades", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


def main():
    print("=== Event Study Analysis ===\n")

    # Load panel
    panel = pd.read_parquet(ANALYSIS_DIR / "monthly_panel.parquet")
    print(f"Loaded panel: {len(panel):,} rows")

    # Compute CARs — fallen angels
    print("\nComputing fallen angel CARs...")
    fa_cars = compute_cars(panel, "fallen_angel", "event_time", "ret_eom")
    print(f"  Event times: {fa_cars['event_time'].min():.0f} to {fa_cars['event_time'].max():.0f}")

    # Compute CARs — controls
    print("Computing control CARs...")
    ctrl_cars = compute_cars(panel, "control_downgrade", "event_time_ctrl", "ret_eom")

    # ─── Figure 1: Main event study ───
    print("\nGenerating Figure 1: Event study plot...")
    plot_event_study(
        fa_cars, ctrl_cars,
        title="Cumulative abnormal returns around fallen angel downgrades",
        save_path=str(FIGURES_DIR / "fig1_event_study_cars.png")
    )

    # ─── Table: CAR at standard horizons ───
    print("Generating CAR table...")
    car_table = compute_car_table(fa_cars, ctrl_cars)
    print("\n" + car_table.to_string(index=False, float_format="%.2f"))
    car_table.to_csv(TABLES_DIR / "table2_car_horizons.csv", index=False)
    print(f"\n  Saved: {TABLES_DIR / 'table2_car_horizons.csv'}")

    # ─── Figure 2: Spread LEVELS (not cumulated changes) ───
    print("\nGenerating Figure 2: Spread levels around event...")
    plot_spread_levels(
        panel,
        save_path=str(FIGURES_DIR / "fig2_spread_levels.png")
    )

    print("\nDone — event study complete.")


if __name__ == "__main__":
    main()
