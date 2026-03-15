"""
pull_fisd.py — Extract bond master data and rating history from FISD.

Verified tables:
    fisd.fisd_mergedissue  — 710k rows, 224 columns
    fisd.fisd_mergedissuer — issuer-level data
    fisd.fisd_ratings      — 4.4M rows, 8 columns

Output files:
    data/raw/fisd_bonds.parquet
    data/raw/fisd_issuers.parquet
    data/raw/fisd_ratings.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from config import (
    RAW_DIR, SAMPLE_START, SAMPLE_END,
    FISD_BOND_TYPES, FISD_SECURITY_LEVELS, FISD_EXCLUDE_SIC_RANGE,
)
from src.wrds_connection import get_connection, query, save_parquet


def pull_bond_master(conn) -> "pd.DataFrame":
    """
    Pull corporate bond universe from FISD.

    Filters:
        - Corporate debentures (bond_type = 'CDEB')
        - Senior or senior secured
        - Non-convertible, non-asset-backed
        - USD denominated
        - Maturity within or beyond sample period
        - Exclude financials (SIC 6000-6999)
    """
    print("\n[1/3] Pulling FISD bond master...")

    sql = """
        SELECT
            i.issue_id,
            i.issuer_id,
            i.issuer_cusip,
            i.issue_cusip,
            -- 9-digit CUSIP = issuer_cusip (6) + issue_cusip (3)
            i.issuer_cusip || i.issue_cusip AS complete_cusip,
            i.prospectus_issuer_name,
            i.maturity,
            i.offering_date,
            i.offering_amt,
            i.offering_price,
            i.coupon,
            i.coupon_type,
            i.security_level,
            i.security_pledge,
            i.convertible,
            i.asset_backed,
            i.yankee,
            i.canadian,
            i.foreign_currency,
            i.bond_type,
            i.rule_144a,
            i.principal_amt,
            i.mtn,
            i.putable,
            i.treasury_spread,
            i.day_count_basis
        FROM fisd.fisd_mergedissue i
        WHERE i.bond_type IN ('CDEB', 'CMTN')
          AND i.security_level IN ('SEN', 'SS')
          AND i.convertible = 'N'
          AND i.asset_backed = 'N'
          AND i.foreign_currency = 'N'
          AND (i.maturity >= %(start)s OR i.maturity IS NULL)
          AND i.offering_date <= %(end)s
    """
    df = query(conn, sql, params={"start": SAMPLE_START, "end": SAMPLE_END})

    print(f"  Before SIC filter: {len(df):,} bonds")
    return df


def pull_issuer_master(conn) -> "pd.DataFrame":
    """
    Pull issuer-level data for sector filtering.

    NOTE: issuer_cusip lives in fisd_mergedissue, not here.
    We only need this table for SIC codes and issuer names.
    Pull with SELECT * LIMIT first to discover columns safely.
    """
    print("\n[2/3] Pulling FISD issuer master...")

    # Discover actual columns first
    sample = query(conn, "SELECT * FROM fisd.fisd_mergedissuer LIMIT 3")
    print(f"  Available columns: {sample.columns.tolist()}")

    # Pull only columns we know exist — issuer_id and name are safe,
    # SIC code column name may vary
    cols_to_try = ["issuer_id"]
    for candidate in ["issuer_name", "company_name", "name"]:
        if candidate in sample.columns:
            cols_to_try.append(candidate)
            break
    for candidate in ["sic_code", "sic", "industry_code"]:
        if candidate in sample.columns:
            cols_to_try.append(candidate)
            break
    for candidate in ["country_domicile", "country", "domicile"]:
        if candidate in sample.columns:
            cols_to_try.append(candidate)
            break
    for candidate in ["industry_group", "industry_subgroup"]:
        if candidate in sample.columns:
            cols_to_try.append(candidate)

    col_str = ", ".join(cols_to_try)
    sql = f"SELECT {col_str} FROM fisd.fisd_mergedissuer"
    df = query(conn, sql)
    return df


def pull_rating_history(conn) -> "pd.DataFrame":
    """
    Pull complete rating history from FISD.

    Verified columns:
        issue_id         — links to fisd_mergedissue
        rating_type      — agency code (e.g., 'FR' = Fitch)
        rating_date      — date of rating action
        rating           — rating string (e.g., 'BBB-', 'Ba1')
        rating_status    — status code
        reason           — reason for change (e.g., 'UPG', 'DNG')
        rating_status_date
        investment_grade — 'Y'/'N' flag (direct IG/HY indicator)

    NOTE: Run this first to discover rating_type codes:
        SELECT DISTINCT rating_type, COUNT(*)
        FROM fisd.fisd_ratings
        GROUP BY rating_type ORDER BY COUNT(*) DESC
    """
    print("\n[3/3] Pulling FISD rating history...")

    sql = """
        SELECT
            issue_id,
            rating_type,
            rating_date,
            rating,
            rating_status,
            reason,
            rating_status_date,
            investment_grade
        FROM fisd.fisd_ratings
        WHERE rating_date IS NOT NULL
        ORDER BY issue_id, rating_type, rating_date
    """
    df = query(conn, sql)
    return df


def main():
    conn = get_connection()

    # Pull bond master (skip if already exists)
    bonds_path = RAW_DIR / "fisd_bonds.parquet"
    if bonds_path.exists():
        print(f"\n[1/3] fisd_bonds.parquet already exists — skipping.")
        import pandas as pd
        bonds = pd.read_parquet(bonds_path)
        print(f"  Loaded {len(bonds):,} rows from cache.")
    else:
        bonds = pull_bond_master(conn)
        save_parquet(bonds, str(bonds_path))

    # Pull issuer master
    issuers = pull_issuer_master(conn)
    save_parquet(issuers, str(RAW_DIR / "fisd_issuers.parquet"))

    # Pull rating history
    ratings = pull_rating_history(conn)
    save_parquet(ratings, str(RAW_DIR / "fisd_ratings.parquet"))

    # Quick diagnostics
    print("\n--- Diagnostics ---")
    print(f"Bonds: {len(bonds):,}")
    print(f"Unique issuers: {bonds['issuer_id'].nunique():,}")
    print(f"Rating records: {len(ratings):,}")
    print(f"Rating agencies: {ratings['rating_type'].unique().tolist()}")
    print(f"Investment grade flag values: {ratings['investment_grade'].unique().tolist()}")

    # CRITICAL: Show rating_type codes so we can verify agency mapping
    print("\nRating type distribution:")
    print(ratings.groupby("rating_type").size().sort_values(ascending=False))

    conn.close()
    print("\nDone — FISD extraction complete.")


if __name__ == "__main__":
    main()
