"""
config.py — Project constants, verified WRDS schemas, and file paths.

Fallen Angels, Forced Selling, and Corporate Bond Liquidity
FM405E Structured Project — LSE MSc Finance
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# PROJECT PATHS
# ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
ANALYSIS_DIR = DATA_DIR / "analysis"
OUTPUT_DIR = PROJECT_ROOT / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Create directories
for d in [RAW_DIR, INTERMEDIATE_DIR, ANALYSIS_DIR, TABLES_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# SAMPLE PERIOD
# ─────────────────────────────────────────────────────────────────
SAMPLE_START = "2005-01-01"
SAMPLE_END = "2025-12-31"

# Extra lookback for trailing volatility and pre-event trends
LOOKBACK_START = "2004-01-01"

# ─────────────────────────────────────────────────────────────────
# EVENT STUDY PARAMETERS
# ─────────────────────────────────────────────────────────────────
EVENT_WINDOW_DAYS = (-60, 120)       # trading days around downgrade
EVENT_WINDOW_MONTHS = (-12, 12)      # months around downgrade
ESTIMATION_WINDOW_DAYS = (-250, -61) # for normal-return model

# ─────────────────────────────────────────────────────────────────
# RATING SCALE
# ─────────────────────────────────────────────────────────────────
# Numerical rating: 1 = AAA, ..., 10 = BBB-, 11 = BB+, ..., 22 = D
# The IG/HY boundary is between 10 (BBB-) and 11 (BB+)
IG_HY_BOUNDARY = 10  # ratings <= 10 are IG, >= 11 are HY

# Rating string → numerical mapping (for FISD ratings table)
# VERIFIED against actual rating strings from 00_verify_schemas.py
RATING_MAP = {
    # S&P / Fitch scale (standard)
    "AAA": 1, "AA+": 2, "AA": 3, "AA-": 4,
    "A+": 5, "A": 6, "A-": 7,
    "BBB+": 8, "BBB": 9, "BBB-": 10,
    "BB+": 11, "BB": 12, "BB-": 13,
    "B+": 14, "B": 15, "B-": 16,
    "CCC+": 17, "CCC": 18, "CCC-": 19,
    "CC": 20, "C": 21, "D": 22,
    # S&P special
    "SD": 22,  # selective default → treat as D

    # Moody's scale (numbered)
    "Aaa": 1, "Aa1": 2, "Aa2": 3, "Aa3": 4,
    "A1": 5, "A2": 6, "A3": 7,
    "Baa1": 8, "Baa2": 9, "Baa3": 10,
    "Ba1": 11, "Ba2": 12, "Ba3": 13,
    "B1": 14, "B2": 15, "B3": 16,
    "Caa1": 17, "Caa2": 18, "Caa3": 19,
    "Ca": 20, "C": 21,

    # Moody's legacy (no number) — map to middle of sub-category
    "Aa": 3,   # Aa → Aa2
    "Baa": 9,  # Baa → Baa2
    "Ba": 12,  # Ba → Ba2
    "Caa": 18, # Caa → Caa2

    # Duff & Phelps (DPR) — uses same scale as S&P/Fitch
    "DD": 22,  # DPR default notation
}

# Strings that should be treated as NaN (withdrawn, not rated, etc.)
RATING_IGNORE = {"NR", "NR/NR", "NAV", "SUSP", "0", "WR", "WD", ""}

# Rating agency codes — VERIFIED from 00_verify_schemas.py (2026-03-15)
# FR  = Fitch      (1.6M records, 1894–2091)
# MR  = Moody's    (1.5M records, 1895–2090)
# SPR = S&P        (1.2M records, 1895–2091)
# DPR = Duff & Phelps (140K, ends 2002 — defunct, IGNORE)
# SNP = 43 records, all NR — IGNORE
RATING_AGENCY_SP = "SPR"
RATING_AGENCY_MOODYS = "MR"
RATING_AGENCY_FITCH = "FR"
MAJOR_AGENCIES = [RATING_AGENCY_SP, RATING_AGENCY_MOODYS, RATING_AGENCY_FITCH]

# Reason codes in fisd.fisd_ratings — VERIFIED
# DNG = downgrade (316K), UPG = upgrade (164K), IN = initial (1.9M),
# AFRM = affirm (1.2M), WITH = withdrawal (550K), IL = initial listing (37K)
REASON_DOWNGRADE = "DNG"
REASON_UPGRADE = "UPG"

# Rating class values in wrdsapps.bondret — VERIFIED
BONDRET_IG = "0.IG"
BONDRET_HY = "1.HY"

# ─────────────────────────────────────────────────────────────────
# MERTON MODEL PARAMETERS
# ─────────────────────────────────────────────────────────────────
RECOVERY_RATE = 0.40
DEBT_MATURITY_T = 1.0           # KMV convention
EQUITY_VOL_WINDOW = 252         # trailing trading days

# ─────────────────────────────────────────────────────────────────
# FISD BOND FILTERS
# ─────────────────────────────────────────────────────────────────
# VERIFIED from 00_verify_schemas.py:
#   CDEB = Corporate Debenture (64K bonds)
#   CMTN = Corporate Medium Term Note (214K bonds)
# Many fallen angels are MTNs — include both.
FISD_BOND_TYPES = ("CDEB", "CMTN")
FISD_SECURITY_LEVELS = ("SEN", "SS")       # senior, senior secured
FISD_EXCLUDE_SIC_RANGE = ("6000", "6999")  # financials
FISD_MIN_OFFERING_AMT = 0                  # set >0 to filter small issues
MIN_REMAINING_MATURITY_YEARS = 1.0

# Index eligibility proxy (Bloomberg Agg minimum)
INDEX_ELIGIBLE_MIN_AMT = 300_000  # $300M in thousands (offering_amt units)

# ─────────────────────────────────────────────────────────────────
# TRACE CLEANING THRESHOLDS
# ─────────────────────────────────────────────────────────────────
TRACE_MIN_PRICE = 1.0      # % of par
TRACE_MAX_PRICE = 250.0    # % of par
TRACE_MIN_VOLUME = 10_000  # face value in dollars

# ─────────────────────────────────────────────────────────────────
# VERIFIED WRDS TABLE REFERENCES
# ─────────────────────────────────────────────────────────────────
# All table names verified from WRDS schema discovery on 2026-03-15

WRDS_TABLES = {
    # FISD (LSEG Mergent)
    "fisd_issues":    "fisd.fisd_mergedissue",      # 710k rows, 224 cols
    "fisd_issuers":   "fisd.fisd_mergedissuer",
    "fisd_ratings":   "fisd.fisd_ratings",           # 4.4M rows, 8 cols
    "fisd_redemption": "fisd.fisd_mergedredemption",

    # Bond Returns by WRDS
    "bond_returns":   "wrdsapps.bondret",            # 4.3M rows, 58 cols
    "bond_crsp_link": "wrdsapps.bondcrsp_link",      # pre-built link table

    # WRDS Clean TRACE Enhanced
    "trace_clean":    "wrdsapps.trace_enhanced_clean", # 310M rows, 42 cols

    # Raw TRACE Enhanced (fallback)
    "trace_enhanced": "trace_enhanced.trace_enhanced",
    "trace_144a":     "trace_enhanced.trace_btds144a_enhanced",

    # CRSP
    "crsp_dsf":       "crsp.dsf",
    "crsp_msenames":  "crsp.msenames",

    # Compustat
    "compustat_fundq": "comp.fundq",
    "compustat_company": "comp.company",

    # CRSP-Compustat link
    "ccm_link":       "crsp.ccmxpf_lnkhist",
}

# ─────────────────────────────────────────────────────────────────
# FRED SERIES
# ─────────────────────────────────────────────────────────────────
FRED_SERIES = {
    "DGS1": "1-Year Treasury",
    "DGS2": "2-Year Treasury",
    "DGS3": "3-Year Treasury",
    "DGS5": "5-Year Treasury",
    "DGS7": "7-Year Treasury",
    "DGS10": "10-Year Treasury",
    "DGS20": "20-Year Treasury",
    "DGS30": "30-Year Treasury",
    "DFF": "Effective Federal Funds Rate",
    "BAMLC0A4CBBB": "ICE BofA BBB OAS",
    "VIXCLS": "VIX",
}

# ─────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────
COLOR_TREATMENT = "#b2182b"       # red — fallen angels
COLOR_CONTROL = "#2166ac"         # blue — within-IG downgrades
COLOR_FUNDAMENTAL = "#636363"     # grey — Merton predicted
COLOR_EXCESS = "#e66101"          # orange — non-fundamental component
COLOR_REVERSAL = "#66c2a5"        # teal — reversal phase
