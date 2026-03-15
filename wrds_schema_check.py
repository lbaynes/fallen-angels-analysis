"""
WRDS Schema Discovery — Run this in your local Python environment.
It will print the exact table names and column names for every dataset
we need for the Fallen Angels project.

Takes ~1 minute. Copy-paste the full output back to me.
"""

import wrds

db = wrds.Connection()

# ─────────────────────────────────────────────────────────────────
# 1. LSEG Mergent / FISD — find all tables in the 'fisd' schema
# ─────────────────────────────────────────────────────────────────
print("=" * 70)
print("1. FISD TABLES (fisd schema)")
print("=" * 70)
try:
    fisd_tables = db.list_tables(library="fisd")
    print(f"Tables in 'fisd': {fisd_tables}")
except Exception as e:
    print(f"  ERROR with 'fisd': {e}")
    # Try alternative schema names
    for alt in ["mergent", "mergent_fisd", "lseg_mergent", "lseg"]:
        try:
            tables = db.list_tables(library=alt)
            print(f"  Tables in '{alt}': {tables}")
        except:
            pass

# Find the ratings table and print its columns
print("\n--- FISD Ratings columns ---")
for tbl_name in ["fisd_mergedratings", "fisd_ratings", "ratings",
                  "bondratings", "bond_ratings", "mergedratings"]:
    try:
        cols = db.describe_table(library="fisd", table=tbl_name)
        print(f"  TABLE: fisd.{tbl_name}")
        print(cols.to_string())
        break
    except:
        pass
else:
    print("  Could not find ratings table — check fisd_tables list above")

# Print columns of the bond issues table
print("\n--- FISD Bond Issues columns ---")
for tbl_name in ["fisd_mergedissue", "mergedissue", "bondissue",
                  "bond_issue", "issue"]:
    try:
        cols = db.describe_table(library="fisd", table=tbl_name)
        print(f"  TABLE: fisd.{tbl_name}")
        # Just print first 40 columns to keep output manageable
        print(cols.head(40).to_string())
        print(f"  ... ({len(cols)} columns total)")
        break
    except:
        pass

# ─────────────────────────────────────────────────────────────────
# 2. Bond Returns by WRDS
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("2. BOND RETURNS BY WRDS")
print("=" * 70)
for schema in ["wrdsapps", "wrds", "bondret", "bond_returns"]:
    try:
        tables = db.list_tables(library=schema)
        bond_tables = [t for t in tables if "bond" in t.lower()
                       or "trace" in t.lower() or "ret" in t.lower()]
        if bond_tables:
            print(f"  Schema '{schema}' — relevant tables: {bond_tables}")
            # Describe the main bond returns table
            for t in bond_tables:
                if "ret" in t.lower() and "trace" not in t.lower():
                    cols = db.describe_table(library=schema, table=t)
                    print(f"\n  TABLE: {schema}.{t}")
                    print(cols.to_string())
                    break
    except:
        pass

# Also check for the clean TRACE enhanced file
print("\n--- WRDS Clean Trace Enhanced ---")
for schema in ["wrdsapps", "wrds"]:
    try:
        tables = db.list_tables(library=schema)
        trace_tables = [t for t in tables if "trace" in t.lower()]
        if trace_tables:
            print(f"  Schema '{schema}' — trace tables: {trace_tables}")
            for t in trace_tables:
                if "enhanced" in t.lower() or "enh" in t.lower():
                    cols = db.describe_table(library=schema, table=t)
                    print(f"\n  TABLE: {schema}.{t}")
                    print(cols.head(30).to_string())
                    print(f"  ... ({len(cols)} columns total)")
                    break
    except:
        pass

# ─────────────────────────────────────────────────────────────────
# 3. TRACE Enhanced — raw tables
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("3. TRACE ENHANCED (raw)")
print("=" * 70)
for schema in ["trace_enhanced", "trace", "trace_e"]:
    try:
        tables = db.list_tables(library=schema)
        btds_tables = [t for t in tables if "btds" in t.lower()
                       or "corporate" in t.lower()]
        print(f"  Schema '{schema}' — all tables: {tables}")
        if btds_tables:
            print(f"  Corporate bond tables: {btds_tables}")
            # Describe the first one
            cols = db.describe_table(library=schema, table=btds_tables[0])
            print(f"\n  TABLE: {schema}.{btds_tables[0]}")
            print(cols.head(30).to_string())
            print(f"  ... ({len(cols)} columns total)")
    except:
        pass

# ─────────────────────────────────────────────────────────────────
# 4. Quick sample from ratings table (5 rows)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("4. SAMPLE ROWS FROM RATINGS TABLE")
print("=" * 70)
try:
    # Try the most likely table name first
    sample = db.raw_sql("SELECT * FROM fisd.fisd_mergedratings LIMIT 5")
    print(sample.to_string())
except:
    try:
        sample = db.raw_sql("SELECT * FROM fisd.fisd_ratings LIMIT 5")
        print(sample.to_string())
    except Exception as e:
        print(f"  Could not sample ratings: {e}")

# ─────────────────────────────────────────────────────────────────
# 5. Quick sample from bond returns table (5 rows)
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("5. SAMPLE ROWS FROM BOND RETURNS TABLE")
print("=" * 70)
try:
    sample = db.raw_sql("SELECT * FROM wrdsapps.bondret LIMIT 5")
    print(sample.to_string())
except:
    try:
        sample = db.raw_sql("SELECT * FROM wrdsapps.bond_returns LIMIT 5")
        print(sample.to_string())
    except Exception as e:
        print(f"  Could not sample bond returns: {e}")

# ─────────────────────────────────────────────────────────────────
# 6. CRSP/Compustat link table check
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("6. CRSP-COMPUSTAT LINK TABLE")
print("=" * 70)
try:
    cols = db.describe_table(library="crsp", table="ccmxpf_lnkhist")
    print(f"  TABLE: crsp.ccmxpf_lnkhist")
    print(cols.to_string())
except Exception as e:
    print(f"  ERROR: {e}")

# ─────────────────────────────────────────────────────────────────
# 7. Linking Queries by WRDS — check for bond-equity link
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("7. LINKING QUERIES BY WRDS")
print("=" * 70)
for schema in ["wrdsapps", "wrds"]:
    try:
        tables = db.list_tables(library=schema)
        link_tables = [t for t in tables if "link" in t.lower()
                       or "map" in t.lower() or "xwalk" in t.lower()]
        if link_tables:
            print(f"  Schema '{schema}' — link tables: {link_tables}")
    except:
        pass

db.close()
print("\n" + "=" * 70)
print("DONE. Copy everything above and paste it back to me.")
print("=" * 70)
