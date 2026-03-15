"""
fallen_angel_events.py — Identify fallen angel events and matched controls.

Two complementary approaches:
    A) From fisd.fisd_ratings: exact event dates for daily TRACE analysis
    B) From wrdsapps.bondret: monthly IG→HY transitions for panel analysis

Output files:
    data/intermediate/fallen_angel_events_fisd.parquet   (exact dates)
    data/intermediate/fallen_angel_events_monthly.parquet (monthly)
    data/intermediate/control_downgrades.parquet          (within-IG)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
import re
from config import (
    RAW_DIR, INTERMEDIATE_DIR,
    SAMPLE_START, SAMPLE_END,
    RATING_MAP, RATING_IGNORE, IG_HY_BOUNDARY,
    MAJOR_AGENCIES,
)


def load_raw_data():
    """Load previously extracted raw data."""
    ratings = pd.read_parquet(RAW_DIR / "fisd_ratings.parquet")
    bonds = pd.read_parquet(RAW_DIR / "fisd_bonds.parquet")
    issuers = pd.read_parquet(RAW_DIR / "fisd_issuers.parquet")
    bond_returns = pd.read_parquet(RAW_DIR / "bond_returns.parquet")
    return ratings, bonds, issuers, bond_returns


# ─────────────────────────────────────────────────────────────────
# APPROACH A: Exact event dates from FISD ratings
# ─────────────────────────────────────────────────────────────────

def clean_rating_string(rating_str: str) -> str:
    """
    Clean raw rating strings from FISD before mapping.

    Handles verified edge cases:
        - Fitch "(EXP)" suffix:  "BBB-(EXP)" → "BBB-"
        - S&P combo ratings:     "BBB/A-2"   → "BBB"
                                 "AA-/A-1+"  → "AA-"
        - Whitespace/case:       "  Baa1 "   → "Baa1"
        - NR variants:           "NR/NR"     → "NR"
    """
    if pd.isna(rating_str):
        return ""
    s = str(rating_str).strip()

    # Strip Fitch expected rating suffix
    s = re.sub(r"\(EXP\)$", "", s, flags=re.IGNORECASE)

    # S&P combination ratings: take the part before "/"
    # e.g., "BBB/A-2" → "BBB", "AA-/A-1+" → "AA-"
    if "/" in s:
        s = s.split("/")[0]

    return s.strip()


def map_rating_numeric(rating_str: str) -> float:
    """
    Map rating string to numerical scale (1=AAA, 10=BBB-, 11=BB+, ...).
    Returns NaN for unrecognised, withdrawn, or non-rated strings.

    Handles all edge cases verified from fisd.fisd_ratings on 2026-03-15.
    """
    cleaned = clean_rating_string(rating_str)
    if cleaned in RATING_IGNORE or cleaned == "":
        return np.nan
    return RATING_MAP.get(cleaned, np.nan)


def identify_fallen_angels_fisd(ratings: pd.DataFrame,
                                 bonds: pd.DataFrame,
                                 issuers: pd.DataFrame) -> pd.DataFrame:
    """
    Identify fallen angel events from FISD rating history.

    Definition: First time a bond's rating crosses from IG (≤10) to HY (≥11)
    from any of S&P, Moody's, or Fitch.

    Returns one row per (issue_id, first_event_date) with:
        - issue_id, issuer_id, issuer_cusip, complete_cusip
        - event_date (date of first IG→HY crossing)
        - agency (which agency triggered the event)
        - old_rating, new_rating (string)
        - old_rating_num, new_rating_num (numerical)
        - notches_dropped (new_num - old_num)
    """
    print("\n=== Identifying Fallen Angel Events (FISD) ===")

    # Step 1: Map ratings to numerical scale
    ratings = ratings.copy()
    ratings["rating_num"] = ratings["rating"].apply(map_rating_numeric)
    ratings["rating_date"] = pd.to_datetime(ratings["rating_date"])

    # Filter to major agencies only
    # VERIFIED: SPR = S&P, MR = Moody's, FR = Fitch
    print(f"  Filtering to agencies: {MAJOR_AGENCIES}")
    print(f"  Available rating_type codes: {ratings['rating_type'].unique().tolist()}")

    ratings_major = ratings[ratings["rating_type"].isin(MAJOR_AGENCIES)].copy()
    print(f"  Ratings from major agencies: {len(ratings_major):,}")

    # Drop rows where rating couldn't be mapped (withdrawn, NR, etc.)
    ratings_major = ratings_major.dropna(subset=["rating_num"])
    unmapped = ratings[ratings["rating_type"].isin(MAJOR_AGENCIES) & ratings["rating_num"].isna()]
    if len(unmapped) > 0:
        print(f"  WARNING: {len(unmapped):,} ratings could not be mapped. Sample:")
        print(f"    {unmapped['rating'].value_counts().head(10).to_dict()}")
    print(f"  After dropping unmapped ratings: {len(ratings_major):,}")

    # Step 2: Sort and compute previous rating for each bond × agency
    ratings_major = ratings_major.sort_values(["issue_id", "rating_type", "rating_date"])
    ratings_major["prev_rating_num"] = (
        ratings_major.groupby(["issue_id", "rating_type"])["rating_num"]
        .shift(1)
    )
    ratings_major["prev_rating"] = (
        ratings_major.groupby(["issue_id", "rating_type"])["rating"]
        .shift(1)
    )

    # Step 3: Identify IG → HY crossings
    # Previous rating was IG (≤ boundary), new rating is HY (> boundary)
    crossings = ratings_major[
        (ratings_major["prev_rating_num"] <= IG_HY_BOUNDARY) &
        (ratings_major["rating_num"] > IG_HY_BOUNDARY)
    ].copy()

    print(f"  IG → HY crossings found: {len(crossings):,}")

    # Step 4: Filter to sample period
    crossings = crossings[
        (crossings["rating_date"] >= SAMPLE_START) &
        (crossings["rating_date"] <= SAMPLE_END)
    ]
    print(f"  Within sample period: {len(crossings):,}")

    # Step 5: Keep first crossing per bond (across all agencies)
    crossings = crossings.sort_values("rating_date")
    first_crossings = crossings.groupby("issue_id").first().reset_index()
    print(f"  Unique bonds with first crossing: {len(first_crossings):,}")

    # Step 6: Merge with bond characteristics
    first_crossings = first_crossings.rename(columns={
        "rating_date": "event_date",
        "rating_type": "trigger_agency",
        "rating": "new_rating",
        "prev_rating": "old_rating",
        "rating_num": "new_rating_num",
        "prev_rating_num": "old_rating_num",
    })

    first_crossings["notches_dropped"] = (
        first_crossings["new_rating_num"] - first_crossings["old_rating_num"]
    )

    # Merge bond info
    bond_cols = ["issue_id", "issuer_id", "issuer_cusip", "complete_cusip",
                 "offering_amt", "maturity", "coupon", "security_level"]
    existing_cols = [c for c in bond_cols if c in bonds.columns]
    first_crossings = first_crossings.merge(
        bonds[existing_cols], on="issue_id", how="left"
    )

    # Step 7: Collapse to issuer level (first event across all bonds)
    issuer_events = (
        first_crossings.sort_values("event_date")
        .groupby("issuer_cusip")
        .first()
        .reset_index()
    )
    print(f"  Unique issuer-level fallen angel events: {len(issuer_events):,}")

    return first_crossings, issuer_events


def identify_fallen_angels_second_agency(ratings: pd.DataFrame,
                                         bonds: pd.DataFrame) -> pd.DataFrame:
    """
    Identify the date when the SECOND distinct major agency downgrades a bond
    from IG to HY.

    Logic:
        1) For each (issue_id, rating_type), find IG->HY crossings
        2) Keep the first crossing date per agency
        3) For each issue_id, sort distinct-agency crossings by date
        4) Keep the second one
    """
    print("\n=== Identifying Fallen Angel Events (Second Agency) ===")

    r = ratings.copy()
    r["rating_num"] = r["rating"].apply(map_rating_numeric)
    r["rating_date"] = pd.to_datetime(r["rating_date"])

    r = r[r["rating_type"].isin(MAJOR_AGENCIES)].copy()
    r = r.dropna(subset=["rating_num"])
    r = r.sort_values(["issue_id", "rating_type", "rating_date"])

    r["prev_rating_num"] = r.groupby(["issue_id", "rating_type"])["rating_num"].shift(1)
    r["prev_rating"] = r.groupby(["issue_id", "rating_type"])["rating"].shift(1)

    crossings = r[
        (r["prev_rating_num"] <= IG_HY_BOUNDARY)
        & (r["rating_num"] > IG_HY_BOUNDARY)
    ].copy()

    crossings = crossings[
        (crossings["rating_date"] >= SAMPLE_START)
        & (crossings["rating_date"] <= SAMPLE_END)
    ]

    print(f"  IG -> HY crossings (all agencies): {len(crossings):,}")

    # First IG->HY crossing per bond x agency (distinct agency events)
    agency_first = (
        crossings.sort_values("rating_date")
        .groupby(["issue_id", "rating_type"], as_index=False)
        .first()
    )

    # Rank agency events within each bond by date, keep second agency downgrade
    agency_first = agency_first.sort_values(["issue_id", "rating_date", "rating_type"])
    agency_first["agency_event_rank"] = agency_first.groupby("issue_id").cumcount() + 1
    second_agency = agency_first[agency_first["agency_event_rank"] == 2].copy()

    print(f"  Bonds with second-agency IG -> HY event: {len(second_agency):,}")

    second_agency = second_agency.rename(columns={
        "rating_date": "event_date",
        "rating_type": "trigger_agency",
        "rating": "new_rating",
        "prev_rating": "old_rating",
        "rating_num": "new_rating_num",
        "prev_rating_num": "old_rating_num",
    })
    second_agency["notches_dropped"] = (
        second_agency["new_rating_num"] - second_agency["old_rating_num"]
    )

    bond_cols = [
        "issue_id", "issuer_id", "issuer_cusip", "complete_cusip",
        "offering_amt", "maturity", "coupon", "security_level",
    ]
    existing_cols = [c for c in bond_cols if c in bonds.columns]
    second_agency = second_agency.merge(bonds[existing_cols], on="issue_id", how="left")

    return second_agency


# ─────────────────────────────────────────────────────────────────
# APPROACH B: Monthly transitions from Bond Returns
# ─────────────────────────────────────────────────────────────────

def identify_fallen_angels_monthly(bond_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Identify months where a bond transitions from IG to HY
    using the rating_class column in wrdsapps.bondret.

    This is simpler and gives monthly precision (sufficient for
    the panel regressions). Use FISD for exact dates.
    """
    print("\n=== Identifying Fallen Angel Events (Monthly) ===")

    df = bond_returns.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["cusip", "date"])

    # Previous month's rating class
    df["prev_rating_class"] = df.groupby("cusip")["rating_class"].shift(1)
    df["prev_rating_num"] = df.groupby("cusip")["rating_num"].shift(1)

    # IG → HY transition
    fa_months = df[
        (df["prev_rating_class"] == "0.IG") &
        (df["rating_class"] == "1.HY")
    ].copy()

    print(f"  Monthly IG → HY transitions: {len(fa_months):,}")

    # Keep first transition per bond
    fa_first = fa_months.groupby("cusip").first().reset_index()
    print(f"  Unique bonds: {len(fa_first):,}")

    fa_first = fa_first.rename(columns={"date": "event_month"})

    return fa_first


# ─────────────────────────────────────────────────────────────────
# CONTROL GROUP: Within-IG Downgrades
# ─────────────────────────────────────────────────────────────────

def identify_control_downgrades(bond_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Identify within-IG downgrades as the control group for DiD.

    Control definition: Bond downgraded within IG (e.g., A → BBB, BBB → BBB-)
    but does NOT cross the IG/HY boundary.

    We focus on bonds downgraded to BBB or BBB- (rating_num 9 or 10)
    as these are closest to the fallen angels in pre-event characteristics.
    """
    print("\n=== Identifying Control Downgrades (Within-IG) ===")

    df = bond_returns.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["cusip", "date"])

    df["prev_rating_num"] = df.groupby("cusip")["rating_num"].shift(1)
    df["prev_rating_class"] = df.groupby("cusip")["rating_class"].shift(1)

    # Downgrade within IG: rating_num increased but both ≤ boundary
    controls = df[
        (df["prev_rating_class"] == "0.IG") &
        (df["rating_class"] == "0.IG") &
        (df["rating_num"] > df["prev_rating_num"]) &
        (df["rating_num"].isin([9, 10]))  # BBB or BBB- (close to boundary)
    ].copy()

    print(f"  Within-IG downgrades to BBB/BBB-: {len(controls):,}")

    # Keep first such downgrade per bond
    ctrl_first = controls.groupby("cusip").first().reset_index()
    ctrl_first = ctrl_first.rename(columns={"date": "event_month"})
    print(f"  Unique control bonds: {len(ctrl_first):,}")

    return ctrl_first


def main():
    print("Loading raw data...")
    ratings, bonds, issuers, bond_returns = load_raw_data()

    # Approach A: FISD exact dates
    fa_bonds, fa_issuers = identify_fallen_angels_fisd(ratings, bonds, issuers)
    fa_bonds.to_parquet(INTERMEDIATE_DIR / "fallen_angel_events_fisd.parquet", index=False)
    fa_issuers.to_parquet(INTERMEDIATE_DIR / "fallen_angel_issuer_events.parquet", index=False)

    # Approach A2: second-agency IG->HY dates from FISD ratings
    fa_second_agency = identify_fallen_angels_second_agency(ratings, bonds)
    fa_second_agency.to_parquet(
        INTERMEDIATE_DIR / "fallen_angel_events_second_agency.parquet",
        index=False,
    )

    # Approach B: Monthly from Bond Returns
    fa_monthly = identify_fallen_angels_monthly(bond_returns)
    fa_monthly.to_parquet(INTERMEDIATE_DIR / "fallen_angel_events_monthly.parquet", index=False)

    # Control group
    controls = identify_control_downgrades(bond_returns)
    controls.to_parquet(INTERMEDIATE_DIR / "control_downgrades.parquet", index=False)

    # Summary
    print("\n" + "=" * 60)
    print("FALLEN ANGEL EVENT SUMMARY")
    print("=" * 60)
    print(f"FISD bond-level events:  {len(fa_bonds):,}")
    print(f"FISD issuer-level events: {len(fa_issuers):,}")
    print(f"FISD second-agency events: {len(fa_second_agency):,}")
    print(f"Monthly bond-level events: {len(fa_monthly):,}")
    print(f"Control downgrades:       {len(controls):,}")

    if len(fa_bonds) > 0:
        print(f"\nEvent date range: {fa_bonds['event_date'].min()} to {fa_bonds['event_date'].max()}")
        print(f"Notches dropped — mean: {fa_bonds['notches_dropped'].mean():.1f}, "
              f"median: {fa_bonds['notches_dropped'].median():.0f}")

    print("\nDone — event identification complete.")


if __name__ == "__main__":
    main()
