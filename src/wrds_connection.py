"""
wrds_connection.py — Thin wrapper around wrds.Connection.

Usage:
    from src.wrds_connection import get_connection, query
    conn = get_connection()
    df = query(conn, "SELECT * FROM fisd.fisd_ratings LIMIT 10")
"""

import wrds
import pandas as pd


def get_connection() -> wrds.Connection:
    """Open WRDS connection. Uses .pgpass or prompts interactively."""
    conn = wrds.Connection()
    print("Connected to WRDS.")
    return conn


def query(conn: wrds.Connection, sql: str, params: dict = None) -> pd.DataFrame:
    """Execute SQL query and return DataFrame. Prints row count."""
    df = conn.raw_sql(sql, params=params)
    print(f"  → {len(df):,} rows returned")
    return df


def save_parquet(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to parquet with row count confirmation."""
    df.to_parquet(path, index=False)
    print(f"  → Saved {len(df):,} rows to {path}")
