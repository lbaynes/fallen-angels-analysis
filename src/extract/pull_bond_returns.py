"""
pull_bond_returns.py — Extract monthly bond returns from WRDS.

Verified table: wrdsapps.bondret (4.3M rows, 58 columns)

This is the primary dataset for the monthly panel analysis.
It already contains:
    - Monthly returns (ret_eom)
    - Prices (price_eom)
    - Yields and yield points (yield, t_yld_pt)
    - Bid-ask spread (t_spread)
    - Volume (t_volume, t_dvolume)
    - Duration (duration)
    - Time to maturity (tmt)
    - Ratings by agency (r_sp, r_mr, r_fr — strings)
    - Numerical ratings (n_sp, n_mr, n_fr, rating_num — 1=AAA)
    - IG/HY classification (rating_class — '0.IG' or '1.HY')
    - Bond characteristics (coupon, offering_amt, security_level, etc.)
    - Issue identifier (issue_id — links to FISD)
    - CUSIP (cusip — 9-digit)
    - Issuer stock ticker (company_symbol)

Output: data/raw/bond_returns.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from config import RAW_DIR, SAMPLE_START, SAMPLE_END, LOOKBACK_START
from src.wrds_connection import get_connection, query, save_parquet


def pull_bond_returns(conn, start: str = None, end: str = None) -> "pd.DataFrame":
    """
    Pull monthly bond returns for corporate debentures.

    We pull from LOOKBACK_START (not SAMPLE_START) to get pre-event
    data for bonds that become fallen angels early in the sample.
    """
    if start is None:
        start = LOOKBACK_START
    if end is None:
        end = SAMPLE_END

    print("\nPulling Bond Returns by WRDS...")

    sql = """
        SELECT
            date,
            issue_id,
            cusip,
            bond_sym_id,
            company_symbol,
            bond_type,
            security_level,
            conv,
            offering_date,
            offering_amt,
            offering_price,
            principal_amt,
            maturity,
            coupon,
            day_count_basis,
            ncoups,
            amount_outstanding,

            -- Ratings (string and numerical, by agency)
            r_sp, r_mr, r_fr,
            n_sp, n_mr, n_fr,
            rating_num,
            rating_cat,
            rating_class,

            -- Trading activity
            t_date,
            t_volume,
            t_dvolume,
            t_spread,
            t_yld_pt,
            yield,

            -- Prices
            price_eom_flg,
            price_eom,
            price_ldm,
            price_l5m,

            -- Returns
            ret_eom,
            ret_ldm,
            ret_l5m,

            -- Analytics
            tmt,
            duration,
            gap,

            -- Default info
            defaulted,
            default_date,
            default_type
        FROM wrdsapps.bondret
        WHERE date BETWEEN %(start)s AND %(end)s
          AND bond_type IN ('CDEB', 'CMTN')
          AND security_level IN ('SEN', 'SS')
          AND conv = 0
    """
    df = query(conn, sql, params={"start": start, "end": end})
    return df


def main():
    conn = get_connection()

    df = pull_bond_returns(conn)
    save_parquet(df, str(RAW_DIR / "bond_returns.parquet"))

    # Diagnostics
    print("\n--- Bond Returns Diagnostics ---")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique bonds (cusip): {df['cusip'].nunique():,}")
    print(f"Unique issuers (company_symbol): {df['company_symbol'].nunique():,}")

    print(f"\nRating class distribution:")
    print(df["rating_class"].value_counts(dropna=False))

    print(f"\nret_eom coverage: {df['ret_eom'].notna().mean():.1%}")
    print(f"price_eom coverage: {df['price_eom'].notna().mean():.1%}")
    print(f"yield coverage: {df['yield'].notna().mean():.1%}")
    print(f"t_spread coverage: {df['t_spread'].notna().mean():.1%}")
    print(f"duration coverage: {df['duration'].notna().mean():.1%}")

    conn.close()
    print("\nDone — Bond Returns extraction complete.")


if __name__ == "__main__":
    main()
