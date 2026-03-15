"""
merton_model.py — Solve the Merton structural model and decompose spreads.

Implements the two-equation Merton system from FM405E Chapter VII:
    E = A·Φ(d₁) - N·e^(-rT)·Φ(d₂)           (equity = call on assets)
    σ_E·E = Φ(d₁)·σ_A·A                       (equity vol identity)

where:
    d₁ = [ln(A/N) + (r + σ_A²/2)T] / (σ_A√T)
    d₂ = d₁ - σ_A√T

Then computes Merton-implied credit spread:
    s_Merton = -(1/T)·ln[Φ(d₂) + (A/N)·e^(-rT)·Φ(-d₁)]   (Chapter VII Eq.5)

The "excess spread" = observed spread - Merton spread is the non-fundamental
component attributed to forced selling + liquidity.

Input:
    data/raw/crsp_equity_targeted.parquet
    data/raw/compustat_targeted.parquet
    data/raw/fred_rates.parquet
    data/raw/bondcrsp_link_targeted.parquet
    data/raw/ccm_link.parquet

Output:
    data/intermediate/merton_spreads.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from config import (
    RAW_DIR, INTERMEDIATE_DIR,
    DEBT_MATURITY_T, RECOVERY_RATE,
)


# ─────────────────────────────────────────────────────────────────
# MERTON MODEL CORE
# ─────────────────────────────────────────────────────────────────

def merton_equity_value(A: float, sigma_A: float, N: float,
                        r: float, T: float) -> float:
    """
    Merton model: equity value as a call option on firm assets.
    E = A·Φ(d₁) - N·e^(-rT)·Φ(d₂)
    """
    if A <= 0 or sigma_A <= 0 or N <= 0 or T <= 0:
        return np.nan
    d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)
    return A * norm.cdf(d1) - N * np.exp(-r * T) * norm.cdf(d2)


def merton_equity_vol_identity(A: float, sigma_A: float, E: float,
                                sigma_E: float, N: float,
                                r: float, T: float) -> float:
    """
    Merton volatility identity: σ_E·E = Φ(d₁)·σ_A·A
    Returns the residual (should be zero at solution).
    """
    if A <= 0 or sigma_A <= 0 or N <= 0 or T <= 0:
        return np.nan
    d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    return norm.cdf(d1) * sigma_A * A - sigma_E * E


def solve_merton_system(E: float, sigma_E: float, N: float,
                        r: float, T: float = 1.0,
                        tol: float = 1e-6, max_iter: int = 100) -> tuple:
    """
    Solve the two-equation Merton system for (A, σ_A).

    Uses iterative approach:
        1. Start with σ_A = σ_E (initial guess)
        2. Given σ_A, solve for A from the equity equation
        3. Given A, update σ_A from the volatility identity
        4. Repeat until convergence

    Parameters
    ----------
    E : float — equity market cap ($millions)
    sigma_E : float — annualised equity volatility
    N : float — debt face value ($millions, KMV convention)
    r : float — risk-free rate (annualised, decimal)
    T : float — debt maturity horizon (years, default 1.0)

    Returns
    -------
    (A, sigma_A) or (nan, nan) if solver fails
    """
    if E <= 0 or sigma_E <= 0 or N <= 0:
        return np.nan, np.nan

    sigma_A = sigma_E  # initial guess
    A = E + N          # initial guess: assets = equity + debt

    for _ in range(max_iter):
        sigma_A_old = sigma_A

        # Step 1: Given σ_A, solve for A from equity equation
        # E = A·Φ(d₁) - N·e^(-rT)·Φ(d₂)
        # This is monotonically increasing in A, so use root-finding
        def equity_residual(A_trial):
            return merton_equity_value(A_trial, sigma_A, N, r, T) - E

        try:
            A = brentq(equity_residual, N * 0.01, (E + N) * 5, xtol=tol)
        except (ValueError, RuntimeError):
            return np.nan, np.nan

        # Step 2: Given A, update σ_A from volatility identity
        # σ_E·E = Φ(d₁)·σ_A·A  →  σ_A = σ_E·E / (Φ(d₁)·A)
        d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
        phi_d1 = norm.cdf(d1)
        if phi_d1 * A > 0:
            sigma_A = sigma_E * E / (phi_d1 * A)
        else:
            return np.nan, np.nan

        # Check convergence
        if abs(sigma_A - sigma_A_old) < tol:
            break

    return A, sigma_A


def merton_default_probability(A: float, sigma_A: float, N: float,
                                r: float, T: float) -> float:
    """
    Risk-neutral probability of default: Q(default) = Φ(-d₂).
    """
    if A <= 0 or sigma_A <= 0 or N <= 0 or T <= 0:
        return np.nan
    d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)
    return norm.cdf(-d2)


def merton_distance_to_default(A: float, sigma_A: float, N: float,
                                r: float, T: float) -> float:
    """
    Distance to default: d₂ = [ln(A/N) + (r - σ_A²/2)T] / (σ_A√T).
    Higher DtD = safer.
    """
    if A <= 0 or sigma_A <= 0 or N <= 0 or T <= 0:
        return np.nan
    d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)
    return d2


def merton_implied_spread(A: float, sigma_A: float, N: float,
                           r: float, T: float) -> float:
    """
    Merton model-implied credit spread (Chapter VII, Eq. 5):
        s = -(1/T)·ln[Φ(d₂) + (A/N)·e^(-rT)·Φ(-d₁)]

    Equivalently, using the credit triangle approximation:
        s ≈ (1/T)·LGD·PD_Q

    Returns spread in decimal (multiply by 10000 for bp).
    """
    if A <= 0 or sigma_A <= 0 or N <= 0 or T <= 0:
        return np.nan

    d1 = (np.log(A / N) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)

    # Bond value / face value
    bond_ratio = norm.cdf(d2) + (A / N) * np.exp(-r * T) * norm.cdf(-d1)

    if bond_ratio <= 0 or bond_ratio > np.exp(r * T):
        return np.nan

    # Spread = yield on risky bond - risk-free rate
    spread = -(1 / T) * np.log(bond_ratio)
    return max(spread, 0)  # spread should be non-negative


# ─────────────────────────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────────────────────────

def build_merton_inputs() -> pd.DataFrame:
    """
    Merge CRSP equity data with Compustat balance sheet and FRED rates
    to create quarterly Merton model inputs for each issuer.
    """
    print("Building Merton model inputs...\n")

    # Load data
    crsp = pd.read_parquet(RAW_DIR / "crsp_equity_targeted.parquet")
    compustat = pd.read_parquet(RAW_DIR / "compustat_targeted.parquet")
    fred = pd.read_parquet(RAW_DIR / "fred_rates.parquet")
    ccm = pd.read_parquet(RAW_DIR / "ccm_link.parquet")

    crsp["date"] = pd.to_datetime(crsp["date"])
    compustat["datadate"] = pd.to_datetime(compustat["datadate"])
    fred["date"] = pd.to_datetime(fred["date"])

    # Step 1: Get quarter-end CRSP data (last trading day of each quarter)
    crsp["quarter"] = crsp["date"].dt.to_period("Q")
    crsp_qtr = (
        crsp.sort_values("date")
        .groupby(["permno", "quarter"])
        .last()
        .reset_index()
    )
    crsp_qtr["quarter_date"] = crsp_qtr["quarter"].dt.to_timestamp("Q")
    print(f"  CRSP quarterly: {len(crsp_qtr):,} permno-quarters")

    # Step 2: Link permno → gvkey
    ccm["linkdt"] = pd.to_datetime(ccm["linkdt"])
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))

    # For each permno-quarter, find the valid gvkey
    crsp_qtr = crsp_qtr.merge(ccm[["permno", "gvkey", "linkdt", "linkenddt"]],
                               on="permno", how="left")
    crsp_qtr = crsp_qtr[
        (crsp_qtr["date"] >= crsp_qtr["linkdt"]) &
        (crsp_qtr["date"] <= crsp_qtr["linkenddt"])
    ]
    # Keep one link per permno-quarter (prefer primary)
    crsp_qtr = crsp_qtr.sort_values(["permno", "quarter", "linkdt"]).drop_duplicates(
        subset=["permno", "quarter"], keep="last"
    )
    print(f"  After CCM link: {len(crsp_qtr):,}")

    # Step 3: Merge with Compustat (match by gvkey and nearest prior quarter)
    compustat["quarter"] = compustat["datadate"].dt.to_period("Q")
    merged = crsp_qtr.merge(
        compustat[["gvkey", "quarter", "debt_face", "dlcq", "dlttq", "atq"]],
        on=["gvkey", "quarter"], how="left"
    )
    print(f"  After Compustat merge: {len(merged):,}")
    print(f"  debt_face coverage: {merged['debt_face'].notna().mean():.1%}")

    # Step 4: Merge risk-free rate (1-year Treasury, quarterly average)
    if "DGS1" in fred.columns:
        fred_qtr = fred.set_index("date")["DGS1"].resample("QE").mean().reset_index()
        fred_qtr.columns = ["quarter_date", "rfr"]
        fred_qtr["rfr"] = fred_qtr["rfr"] / 100  # convert from % to decimal
        merged["quarter_date"] = merged["quarter"].dt.to_timestamp("Q")
        merged = merged.merge(fred_qtr, on="quarter_date", how="left")
        # Fill missing with 2% default
        merged["rfr"] = merged["rfr"].fillna(0.02)
    else:
        print("  WARNING: DGS1 not in FRED data. Using 2% default rate.")
        merged["rfr"] = 0.02

    # Filter to rows with all required inputs
    required = ["mktcap", "sigma_e", "debt_face", "rfr"]
    complete = merged.dropna(subset=required)
    complete = complete[complete["debt_face"] > 0]
    complete = complete[complete["mktcap"] > 0]
    complete = complete[complete["sigma_e"] > 0]
    print(f"  Complete Merton inputs: {len(complete):,} / {len(merged):,}")

    return complete


def compute_merton_panel(inputs: pd.DataFrame) -> pd.DataFrame:
    """
    Solve the Merton model for each issuer-quarter and compute implied spreads.
    """
    print(f"\nSolving Merton model for {len(inputs):,} observations...")

    results = []
    n_solved = 0
    n_failed = 0

    for row in inputs.itertuples(index=False):
        E = row.mktcap
        sigma_E = row.sigma_e
        N = row.debt_face
        r = row.rfr
        T = DEBT_MATURITY_T

        A, sigma_A = solve_merton_system(E, sigma_E, N, r, T)

        if np.isnan(A):
            n_failed += 1
            results.append({
                "permno": row.permno,
                "gvkey": getattr(row, "gvkey", np.nan),
                "quarter": row.quarter,
                "quarter_date": getattr(row, "quarter_date", pd.NaT),
                "mktcap": E,
                "sigma_e": sigma_E,
                "debt_face": N,
                "rfr": r,
                "A": np.nan,
                "sigma_A": np.nan,
                "leverage": np.nan,
                "dtd": np.nan,
                "pd_q": np.nan,
                "merton_spread": np.nan,
                "merton_spread_bp": np.nan,
                "credit_triangle_spread_bp": np.nan,
            })
            continue

        dtd = merton_distance_to_default(A, sigma_A, N, r, T)
        pd_q = merton_default_probability(A, sigma_A, N, r, T)
        spread = merton_implied_spread(A, sigma_A, N, r, T)

        results.append({
            "permno": row.permno,
            "gvkey": getattr(row, "gvkey", np.nan),
            "quarter": row.quarter,
            "quarter_date": getattr(row, "quarter_date", pd.NaT),
            "mktcap": E,
            "sigma_e": sigma_E,
            "debt_face": N,
            "rfr": r,
            "A": A,
            "sigma_A": sigma_A,
            "leverage": N / A if A > 0 else np.nan,
            "dtd": dtd,
            "pd_q": pd_q,
            "merton_spread": spread,
            "merton_spread_bp": spread * 10000,
            # Credit triangle approximation (Ch VIII): s ≈ λ·LGD
            "credit_triangle_spread_bp": pd_q * (1 - RECOVERY_RATE) * 10000 / T
                if not np.isnan(pd_q) else np.nan,
        })
        n_solved += 1

        if (n_solved + n_failed) % 500 == 0:
            print(f"  Processed {n_solved + n_failed:,} "
                  f"(solved: {n_solved:,}, failed: {n_failed:,})")

    result_df = pd.DataFrame(results)

    # Robustness pass: recompute model-implied spread at T=5 years.
    print("\nComputing T=5 robustness spread variant...")
    spreads_t5 = []
    for row in result_df.itertuples(index=False):
        E = row.mktcap
        sigma_E = row.sigma_e
        N = row.debt_face
        r = row.rfr

        A_t5, sigma_A_t5 = solve_merton_system(E, sigma_E, N, r, T=5.0)
        if np.isnan(A_t5):
            spreads_t5.append(np.nan)
            continue

        spread_t5 = merton_implied_spread(A_t5, sigma_A_t5, N, r, T=5.0)
        spreads_t5.append(spread_t5 * 10000 if not np.isnan(spread_t5) else np.nan)

    result_df["merton_spread_bp_t5"] = spreads_t5

    print(f"\n  Total: {len(result_df):,}")
    print(f"  Solved: {n_solved:,} ({n_solved/len(result_df)*100:.1f}%)")
    print(f"  Failed: {n_failed:,}")

    if n_solved > 0:
        solved = result_df[result_df["merton_spread_bp"].notna()]
        print(f"\n  Merton spread (bp) — mean: {solved['merton_spread_bp'].mean():.0f}, "
              f"median: {solved['merton_spread_bp'].median():.0f}, "
              f"p95: {solved['merton_spread_bp'].quantile(0.95):.0f}")
        if solved["merton_spread_bp_t5"].notna().any():
            print(f"  Merton spread T=5 (bp) — mean: {solved['merton_spread_bp_t5'].mean():.0f}, "
                  f"median: {solved['merton_spread_bp_t5'].median():.0f}, "
                  f"p95: {solved['merton_spread_bp_t5'].quantile(0.95):.0f}")
        print(f"  DtD — mean: {solved['dtd'].mean():.2f}, "
              f"median: {solved['dtd'].median():.2f}")
        print(f"  PD_Q — mean: {solved['pd_q'].mean():.4f}, "
              f"median: {solved['pd_q'].median():.4f}")

    return result_df


def main():
    # Build inputs
    inputs = build_merton_inputs()

    if len(inputs) == 0:
        print("ERROR: No complete Merton inputs. Check CRSP/Compustat data.")
        return

    # Solve Merton
    merton_df = compute_merton_panel(inputs)

    # Save
    out_path = INTERMEDIATE_DIR / "merton_spreads.parquet"
    merton_df.to_parquet(out_path, index=False)
    print(f"\nSaved to {out_path}")
    print("Done — Merton model computation complete.")


if __name__ == "__main__":
    main()
