"""
pull_equity.py — Extract CRSP equity data and bond-equity links.

Verified tables:
    wrdsapps.bondcrsp_link   — pre-built bond-to-equity link
    crsp.ccmxpf_lnkhist      — CRSP-Compustat link (permno ↔ gvkey)
    crsp.dsf                  — daily stock file
    comp.fundq                — quarterly balance sheet

This script pulls:
    1. The bond-CRSP link table (bonds → permno → gvkey)
    2. CRSP daily equity data for matched issuers
    3. Compustat quarterly balance sheet data for matched issuers

Output files:
    data/raw/bondcrsp_link.parquet
    data/raw/ccm_link.parquet
    data/raw/crsp_equity.parquet
    data/raw/compustat_fundq.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from config import RAW_DIR, LOOKBACK_START, SAMPLE_END
from src.wrds_connection import get_connection, query, save_parquet


def pull_bondcrsp_link(conn) -> "pd.DataFrame":
    """
    Pull the pre-built bond-to-equity linking table.

    VERIFIED structure (wrdsapps.bondcrsp_link, 358K rows):
        cusip         — 9-digit bond CUSIP
        permno        — CRSP stock identifier
        permco        — CRSP company identifier
        trace_startdt — start of TRACE coverage
        trace_enddt   — end of TRACE coverage
        crsp_startdt  — start of CRSP coverage
        crsp_enddt    — end of CRSP coverage
        link_startdt  — start of valid link period
        link_enddt    — end of valid link period
    """
    print("\n[1/4] Pulling bond-CRSP link table...")

    sql = """
        SELECT cusip, permno, permco,
               link_startdt, link_enddt,
               trace_startdt, trace_enddt,
               crsp_startdt, crsp_enddt
        FROM wrdsapps.bondcrsp_link
    """
    df = query(conn, sql)
    return df


def pull_ccm_link(conn) -> "pd.DataFrame":
    """
    Pull CRSP-Compustat link table (permno ↔ gvkey).

    Verified table: crsp.ccmxpf_lnkhist
    Columns: gvkey, linkprim, liid, linktype, lpermno, lpermco,
             linkdt, linkenddt
    """
    print("\n[2/4] Pulling CRSP-Compustat link table...")

    sql = """
        SELECT
            gvkey,
            lpermno AS permno,
            lpermco AS permco,
            linktype,
            linkprim,
            linkdt,
            linkenddt
        FROM crsp.ccmxpf_lnkhist
        WHERE linktype IN ('LC', 'LU')
          AND linkprim IN ('P', 'C')
    """
    df = query(conn, sql)
    return df


def pull_crsp_equity(conn, permnos: list) -> "pd.DataFrame":
    """
    Pull daily CRSP equity data for a list of permnos.

    Starts from LOOKBACK_START to allow trailing 252-day vol
    computation before the sample period begins.
    """
    print(f"\n[3/4] Pulling CRSP equity data for {len(permnos):,} permnos...")

    if len(permnos) == 0:
        print("  WARNING: No permnos provided. Skipping.")
        import pandas as pd
        return pd.DataFrame()

    # Convert permnos to comma-separated string for SQL IN clause
    permno_str = ",".join(str(int(p)) for p in permnos if p == p)  # skip NaN

    sql = f"""
        SELECT
            a.permno,
            a.date,
            a.prc,
            a.ret,
            a.shrout,
            a.vol
        FROM crsp.dsf a
        WHERE a.permno IN ({permno_str})
          AND a.date BETWEEN %(start)s AND %(end)s
    """
    df = query(conn, sql, params={"start": LOOKBACK_START, "end": SAMPLE_END})
    return df


def pull_compustat(conn, gvkeys: list) -> "pd.DataFrame":
    """
    Pull quarterly balance sheet data from Compustat.

    Key variables for Merton model:
        dlcq  — debt in current liabilities (short-term)
        dlttq — long-term debt
        atq   — total assets
        ceqq  — common equity
    """
    print(f"\n[4/4] Pulling Compustat quarterly data for {len(gvkeys):,} gvkeys...")

    if len(gvkeys) == 0:
        print("  WARNING: No gvkeys provided. Skipping.")
        import pandas as pd
        return pd.DataFrame()

    gvkey_str = ",".join(f"'{g}'" for g in gvkeys if g == g)

    sql = f"""
        SELECT
            gvkey,
            datadate,
            fyearq,
            fqtr,
            dlcq,
            dlttq,
            atq,
            ltq,
            ceqq,
            cshoq,
            prccq,
            sic
        FROM comp.fundq
        WHERE gvkey IN ({gvkey_str})
          AND datadate BETWEEN %(start)s AND %(end)s
          AND indfmt = 'INDL'
          AND datafmt = 'STD'
          AND popsrc = 'D'
          AND consol = 'C'
        ORDER BY gvkey, datadate
    """
    df = query(conn, sql, params={"start": LOOKBACK_START, "end": SAMPLE_END})
    return df


def main():
    conn = get_connection()

    # Step 1: Bond-CRSP link
    bond_link = pull_bondcrsp_link(conn)
    save_parquet(bond_link, str(RAW_DIR / "bondcrsp_link.parquet"))

    # Step 2: CCM link
    ccm_link = pull_ccm_link(conn)
    save_parquet(ccm_link, str(RAW_DIR / "ccm_link.parquet"))

    # Step 3: Get unique permnos from bond link
    # VERIFIED columns: cusip, permno, permco, trace_startdt, trace_enddt,
    #                   crsp_startdt, crsp_enddt, link_startdt, link_enddt
    if "permno" in bond_link.columns:
        permnos = bond_link["permno"].dropna().unique().tolist()
    else:
        print(f"  ERROR: No 'permno' column. Columns: {bond_link.columns.tolist()}")
        permnos = []

    print(f"\n  Unique permnos from bond link: {len(permnos):,}")

    # For CRSP, limit to a manageable number if needed
    # (pulling all permnos may be very large)
    if len(permnos) > 5000:
        print(f"  NOTE: {len(permnos):,} permnos is large. Consider filtering to")
        print(f"  fallen angel issuers only after event identification.")

    # Step 4: Pull CRSP — defer to after event identification
    # to avoid pulling equity data for all ~5000+ issuers
    print("\n  CRSP equity pull deferred — run after fallen angel events identified.")
    print("  This avoids pulling unnecessary data for issuers we won't analyze.")

    # Step 5: Pull CCM link for gvkey mapping
    # Defer Compustat pull similarly

    conn.close()
    print("\nDone — link tables extracted. Run pull_crsp_targeted.py after event ID.")


if __name__ == "__main__":
    main()
