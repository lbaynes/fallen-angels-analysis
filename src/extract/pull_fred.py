"""
pull_fred.py — Pull Treasury yields and macro controls from FRED.

No WRDS needed — uses pandas_datareader or direct CSV download.

Output: data/raw/fred_rates.parquet
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
from config import RAW_DIR, SAMPLE_START, SAMPLE_END, FRED_SERIES


def pull_fred_series() -> pd.DataFrame:
    """
    Pull all FRED series using pandas_datareader.
    Falls back to direct CSV download if datareader fails.
    """
    print("\nPulling FRED data...")

    series_ids = list(FRED_SERIES.keys())

    try:
        from pandas_datareader import data as pdr
        df = pdr.DataReader(series_ids, "fred", SAMPLE_START, SAMPLE_END)
        print(f"  → {len(df):,} rows, {len(df.columns)} series via pandas_datareader")

    except Exception as e:
        print(f"  pandas_datareader failed: {e}")
        print("  Falling back to direct FRED CSV download...")

        frames = []
        for sid in series_ids:
            url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                   f"?id={sid}&cosd={SAMPLE_START}&coed={SAMPLE_END}")
            try:
                s = pd.read_csv(url, index_col=0, parse_dates=True)
                s.columns = [sid]
                frames.append(s)
                print(f"    {sid}: {len(s):,} rows")
            except Exception as e2:
                print(f"    WARNING: Could not pull {sid}: {e2}")

        if frames:
            df = pd.concat(frames, axis=1)
        else:
            print("  ERROR: No FRED data could be pulled.")
            return pd.DataFrame()

    # Clean
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")

    return df


def main():
    df = pull_fred_series()
    if len(df) > 0:
        df.to_parquet(RAW_DIR / "fred_rates.parquet", index=False)
        print(f"  Saved to {RAW_DIR / 'fred_rates.parquet'}")
    print("\nDone — FRED extraction complete.")


if __name__ == "__main__":
    main()
