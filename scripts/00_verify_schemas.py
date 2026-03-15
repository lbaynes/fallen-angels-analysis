"""
00_verify_schemas.py — Run this FIRST before any extraction.

Quick verification queries to confirm:
    1. Rating agency codes in fisd.fisd_ratings
    2. Bond Returns column availability
    3. TRACE Clean Enhanced column availability
    4. Bond-CRSP link table structure

Takes ~2 minutes. Review output carefully before proceeding.
"""

import wrds
import pandas as pd

db = wrds.Connection()

# ─────────────────────────────────────────────────────────────────
# 1. FISD RATING AGENCY CODES
# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("1. FISD RATING AGENCY CODES")
print("=" * 60)

rating_types = db.raw_sql("""
    SELECT rating_type, COUNT(*) AS n,
           MIN(rating_date) AS first_date,
           MAX(rating_date) AS last_date
    FROM fisd.fisd_ratings
    WHERE rating_date IS NOT NULL
    GROUP BY rating_type
    ORDER BY n DESC
""")
print(rating_types.to_string(index=False))
print()

# Show sample ratings for each major agency
for rt in rating_types["rating_type"].head(5):
    print(f"\nSample ratings for type '{rt}':")
    sample = db.raw_sql(f"""
        SELECT DISTINCT rating
        FROM fisd.fisd_ratings
        WHERE rating_type = '{rt}'
          AND rating IS NOT NULL
        ORDER BY rating
        LIMIT 30
    """)
    print(f"  {sample['rating'].tolist()}")

# ─────────────────────────────────────────────────────────────────
# 2. INVESTMENT_GRADE FLAG VALUES
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. INVESTMENT_GRADE FLAG")
print("=" * 60)

ig_flag = db.raw_sql("""
    SELECT investment_grade, COUNT(*) AS n
    FROM fisd.fisd_ratings
    GROUP BY investment_grade
""")
print(ig_flag.to_string(index=False))

# ─────────────────────────────────────────────────────────────────
# 3. REASON CODES (upgrade, downgrade, etc.)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. RATING REASON CODES")
print("=" * 60)

reasons = db.raw_sql("""
    SELECT reason, COUNT(*) AS n
    FROM fisd.fisd_ratings
    WHERE reason IS NOT NULL
    GROUP BY reason
    ORDER BY n DESC
""")
print(reasons.to_string(index=False))

# ─────────────────────────────────────────────────────────────────
# 4. BOND-CRSP LINK TABLE STRUCTURE
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. BOND-CRSP LINK TABLE")
print("=" * 60)

link_sample = db.raw_sql("SELECT * FROM wrdsapps.bondcrsp_link LIMIT 5")
print(f"Columns: {link_sample.columns.tolist()}")
print(link_sample.to_string())

link_count = db.raw_sql("SELECT COUNT(*) AS n FROM wrdsapps.bondcrsp_link")
print(f"\nTotal rows: {link_count['n'].iloc[0]:,}")

# ─────────────────────────────────────────────────────────────────
# 5. QUICK FALLEN ANGEL COUNT (sanity check)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. QUICK FALLEN ANGEL SANITY CHECK")
print("=" * 60)
print("Counting IG→HY transitions in wrdsapps.bondret...")

fa_count = db.raw_sql("""
    WITH lagged AS (
        SELECT cusip, date, rating_class,
               LAG(rating_class) OVER (PARTITION BY cusip ORDER BY date) AS prev_class
        FROM wrdsapps.bondret
        WHERE bond_type = 'CDEB'
          AND date BETWEEN '2005-01-01' AND '2025-12-31'
    )
    SELECT
        EXTRACT(YEAR FROM date) AS year,
        COUNT(*) AS n_transitions
    FROM lagged
    WHERE prev_class = '0.IG' AND rating_class = '1.HY'
    GROUP BY EXTRACT(YEAR FROM date)
    ORDER BY year
""")
print(fa_count.to_string(index=False))
print(f"\nTotal IG→HY transitions: {fa_count['n_transitions'].sum():,}")

# ─────────────────────────────────────────────────────────────────
# 6. YIELD COVERAGE IN TRACE CLEAN
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("6. YIELD COVERAGE IN WRDS CLEAN TRACE ENHANCED")
print("=" * 60)

yld_coverage = db.raw_sql("""
    SELECT
        COUNT(*) AS total_trades,
        COUNT(yld_pt) AS has_yield,
        ROUND(100.0 * COUNT(yld_pt) / COUNT(*), 1) AS pct_with_yield
    FROM wrdsapps.trace_enhanced_clean
    WHERE trd_exctn_dt BETWEEN '2020-01-01' AND '2020-12-31'
""")
print(f"2020 sample:")
print(yld_coverage.to_string(index=False))

# ─────────────────────────────────────────────────────────────────
# 7. FISD BOND TYPE DISTRIBUTION (verify CDEB filter)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("7. FISD BOND TYPE DISTRIBUTION")
print("=" * 60)

bond_types = db.raw_sql("""
    SELECT bond_type, COUNT(*) AS n
    FROM fisd.fisd_mergedissue
    WHERE bond_type IS NOT NULL
    GROUP BY bond_type
    ORDER BY n DESC
    LIMIT 10
""")
print(bond_types.to_string(index=False))

db.close()

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)
print("""
ACTION ITEMS:
1. Check rating_type codes above → update config.py:
   RATING_AGENCY_SP, RATING_AGENCY_MOODYS, RATING_AGENCY_FITCH

2. Check fallen angel counts per year — should see spikes in
   2008-09, 2015-16, 2020. If total is 0, something is wrong.

3. Check yield coverage in TRACE — if < 50%, we need to compute
   yields from prices using the coupon schedule.

4. Check bond-CRSP link columns — update pull_equity.py if needed.

5. Paste this output back to me and I will finalize the code.
""")
