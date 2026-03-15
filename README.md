# Fallen Angels, Forced Selling, and Corporate Bond Liquidity

**FM405E Structured Project — LSE MSc Finance**

## Quick Start

```bash
pip install -r requirements.txt
```

## Execution Order

**Run these in order. Each step depends on the previous.**

### Step 0: Verify WRDS schemas
```bash
python scripts/00_verify_schemas.py
```
Review the output carefully. Update `config.py` with the correct
rating agency codes (`RATING_AGENCY_SP`, `RATING_AGENCY_MOODYS`).

### Step 1: Extract all raw data
```bash
python scripts/01_extract_all.py
```
Pulls: FISD bonds + ratings, Bond Returns by WRDS, FRED, link tables.
Output goes to `data/raw/`.

### Step 2: Identify fallen angel events
```bash
python scripts/02_identify_events.py
```
Identifies IG→HY transitions and within-IG control downgrades.
Output goes to `data/intermediate/`.

### Step 3: Pull TRACE and equity data for events
```bash
python src/extract/pull_trace_liquidity.py
python src/extract/pull_equity.py  # then targeted CRSP/Compustat pull
```

### Steps 4+: Analysis (to be built in Phase 3)
- Merton model computation
- Liquidity measure construction
- Event study
- Panel regressions
- Tables and figures

## Project Structure

```
fallen-angels/
├── config.py                         # All constants and verified schemas
├── requirements.txt
├── src/
│   ├── wrds_connection.py            # WRDS connection wrapper
│   ├── extract/
│   │   ├── pull_fisd.py              # FISD bonds + ratings
│   │   ├── pull_bond_returns.py      # Bond Returns by WRDS
│   │   ├── pull_equity.py            # CRSP + Compustat + links
│   │   ├── pull_trace_liquidity.py   # TRACE for event windows
│   │   └── pull_fred.py              # Treasury yields + macro
│   └── construct/
│       └── fallen_angel_events.py    # Event identification
├── scripts/
│   ├── 00_verify_schemas.py          # RUN FIRST
│   ├── 01_extract_all.py
│   └── 02_identify_events.py
└── data/
    ├── raw/                          # Parquet from WRDS
    ├── intermediate/                 # Cleaned + events
    └── analysis/                     # Final panels
```

## Verified WRDS Tables

| Dataset | Table | Rows | Status |
|---------|-------|------|--------|
| FISD Issues | `fisd.fisd_mergedissue` | 710K | ✅ Verified |
| FISD Ratings | `fisd.fisd_ratings` | 4.4M | ✅ Verified |
| Bond Returns | `wrdsapps.bondret` | 4.3M | ✅ Verified |
| Bond-CRSP Link | `wrdsapps.bondcrsp_link` | — | ✅ Verified |
| TRACE Clean | `wrdsapps.trace_enhanced_clean` | 310M | ✅ Verified |
| TRACE Enhanced | `trace_enhanced.trace_enhanced` | — | ✅ Available |
| CRSP Daily | `crsp.dsf` | — | ✅ Available |
| Compustat | `comp.fundq` | — | ✅ Available |
| CCM Link | `crsp.ccmxpf_lnkhist` | 120K | ✅ Verified |
