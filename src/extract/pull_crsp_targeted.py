"""
pull_crsp_targeted.py — Pull CRSP equity + Compustat balance sheet
for fallen angel and control issuers ONLY.

Requires:
    data/intermediate/fallen_angel_events_monthly.parquet
    data/intermediate/control_downgrades.parquet
    data/raw/bondcrsp_link.parquet
    data/raw/ccm_link.parquet

Output:
    data/raw/crsp_equity_targeted.parquet
    data/raw/compustat_targeted.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from config import RAW_DIR, INTERMEDIATE_DIR, LOOKBACK_START, SAMPLE_END
from src.wrds_connection import get_connection, query, save_parquet


def get_target_permnos_and_gvkeys():
    """
    Get the set of permnos and gvkeys for fallen angel + control issuers.
    Uses the bond-CRSP link and CCM link tables.
    """
    print("Identifying target issuers...")

    # Load events
    fa = pd.read_parquet(INTERMEDIATE_DIR / "fallen_angel_events_monthly.parquet")
    ctrl = pd.read_parquet(INTERMEDIATE_DIR / "control_downgrades.parquet")
    target_cusips = set(fa["cusip"].unique()) | set(ctrl["cusip"].unique())
    print(f"  Target bond CUSIPs: {len(target_cusips):,}")

    # Load bond-CRSP link
    bond_link = pd.read_parquet(RAW_DIR / "bondcrsp_link.parquet")
    matched = bond_link[bond_link["cusip"].isin(target_cusips)]
    permnos = matched["permno"].dropna().unique()
    print(f"  Matched permnos via bond-CRSP link: {len(permnos):,}")

    # Load CCM link to get gvkeys
    ccm = pd.read_parquet(RAW_DIR / "ccm_link.parquet")
    ccm_matched = ccm[ccm["permno"].isin(permnos)]
    gvkeys = ccm_matched["gvkey"].dropna().unique()
    print(f"  Matched gvkeys via CCM link: {len(gvkeys):,}")

    return permnos, gvkeys, matched


def pull_crsp_targeted(conn, permnos) -> pd.DataFrame:
    """Pull CRSP daily equity data for target permnos."""
    print(f"\nPulling CRSP daily data for {len(permnos):,} permnos...")

    permno_str = ",".join(str(int(p)) for p in permnos)

    sql = f"""
        SELECT permno, date, prc, ret, shrout, vol
        FROM crsp.dsf
        WHERE permno IN ({permno_str})
          AND date BETWEEN %(start)s AND %(end)s
    """
    df = query(conn, sql, params={"start": LOOKBACK_START, "end": SAMPLE_END})

    # Clean
    df["date"] = pd.to_datetime(df["date"])
    df["prc"] = pd.to_numeric(df["prc"], errors="coerce").abs()
    df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
    df["shrout"] = pd.to_numeric(df["shrout"], errors="coerce")

    # Market cap in $millions
    df["mktcap"] = df["prc"] * df["shrout"] / 1000

    # Log returns for volatility
    df["log_ret"] = np.log1p(df["ret"])

    # Trailing 252-day annualised equity volatility
    df = df.sort_values(["permno", "date"])
    df["sigma_e"] = (
        df.groupby("permno")["log_ret"]
        .transform(lambda x: x.rolling(252, min_periods=120).std() * np.sqrt(252))
    )

    print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  mktcap coverage: {df['mktcap'].notna().mean():.1%}")
    print(f"  sigma_e coverage: {df['sigma_e'].notna().mean():.1%}")

    return df


def pull_compustat_targeted(conn, gvkeys) -> pd.DataFrame:
    """Pull Compustat quarterly balance sheet for target gvkeys."""
    print(f"\nPulling Compustat quarterly data for {len(gvkeys):,} gvkeys...")

    gvkey_str = ",".join(f"'{g}'" for g in gvkeys)

    sql = f"""
        SELECT gvkey, datadate, fyearq, fqtr,
             dlcq, dlttq, atq, ltq, ceqq, cshoq, prccq
        FROM comp.fundq
        WHERE gvkey IN ({gvkey_str})
          AND datadate BETWEEN %(start)s AND %(end)s
          AND indfmt = 'INDL' AND datafmt = 'STD'
          AND popsrc = 'D' AND consol = 'C'
        ORDER BY gvkey, datadate
    """
    df = query(conn, sql, params={"start": LOOKBACK_START, "end": SAMPLE_END})

    df["datadate"] = pd.to_datetime(df["datadate"])

    # KMV convention: default barrier = short-term debt + 0.5 * long-term debt
    df["dlcq"] = pd.to_numeric(df["dlcq"], errors="coerce").fillna(0)
    df["dlttq"] = pd.to_numeric(df["dlttq"], errors="coerce").fillna(0)
    df["debt_face"] = df["dlcq"] + 0.5 * df["dlttq"]

    print(f"  Date range: {df['datadate'].min().date()} to {df['datadate'].max().date()}")
    print(f"  debt_face coverage: {(df['debt_face'] > 0).mean():.1%}")

    return df


def main():
    permnos, gvkeys, bond_link_matched = get_target_permnos_and_gvkeys()

    if len(permnos) == 0:
        print("ERROR: No permnos found. Check bond-CRSP link coverage.")
        return

    # Save the matched link for later use
    save_parquet(bond_link_matched, str(RAW_DIR / "bondcrsp_link_targeted.parquet"))

    conn = get_connection()

    # CRSP
    crsp_path = RAW_DIR / "crsp_equity_targeted.parquet"
    if crsp_path.exists():
        print(f"\n  crsp_equity_targeted.parquet already exists — skipping CRSP pull.")
    else:
        crsp = pull_crsp_targeted(conn, permnos)
        save_parquet(crsp, str(crsp_path))

    # Compustat
    if len(gvkeys) > 0:
        compustat = pull_compustat_targeted(conn, gvkeys)
        save_parquet(compustat, str(RAW_DIR / "compustat_targeted.parquet"))
    else:
        print("WARNING: No gvkeys found — skipping Compustat.")

    conn.close()
    print("\nDone — targeted equity/balance sheet extraction complete.")


if __name__ == "__main__":
    main()
