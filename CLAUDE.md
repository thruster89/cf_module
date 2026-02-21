# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

- 모든 응답은 한국어로 작성할 것

## Project Overview

Life insurance actuarial analysis system that extracts insurance product assumptions from SQLite databases, performs actuarial calculations (mortality rates, lapse rates, skewness), and supports database migration to PostgreSQL/Oracle. Korean insurance domain terminology is used throughout.

## Key Dependencies

- Python 3, pandas, numpy (core)
- sqlite3 (built-in, primary database)
- psycopg2 (PostgreSQL migration - install via `pip install psycopg2-binary`)
- oracledb (Oracle migration, optional)

No requirements.txt exists. No formal package manager or build system is configured.

## Running

```bash
# Main actuarial pipeline
python test.py

# Individual calculation modules (each runs standalone)
python timing3.py          # Timing/duration calculations
python qx_read.py          # Mortality rate extraction
python lapse.py            # Lapse rate calculations
python skew.py             # Skewness calculations
python qx_rate_table.py    # Final mortality rate table

# Database migration
python sqlite_to_postgre.py            # Sequential migration
python sqlite_to_postgre_parallel.py   # Parallel migration (ThreadPoolExecutor, 12 workers)
python sqlite_to_postgre_test.py       # Single-table test migration
```

## Architecture

### Data Flow

```
conn.py (config) + queries.json (SQL definitions)
    → query_manager.py (loads queries, calls SQLiteManager)
    → sqlite_manager.py (executes SQL, returns DataFrames)
    → Calculation modules (timing3, qx_read, lapse, skew, etc.)
    → Rate table generation (qx_rate_table, lapse_rate_table)
```

### Database Layer

- **conn.py** - Central configuration: database path, contract parameters (II_INFRC, INFRC_IDNO, ASSM_YM, etc.)
- **queries.json** - All SQL queries stored as JSON. Keys are table names (II_INFRC, IP_R_RSKRT_C, IR_RSKRT_CHR, etc.)
- **sqlite_manager.py** - `SQLiteManager` class wrapping sqlite3, returns `pd.DataFrame`
- **query_manager.py** - `fetch_data(query_name, params, queries)` is the primary data access function used by all modules

### Calculation Modules

Modules execute at import time (top-level code runs on import). Key exports:

- **timing3.py** → `t_values`, `age_values`, `duration_values`, `duration_month_values`, `Timing`, `PASS_Y`, `pterm`, `bterm`, `elapsed_Y`
- **qx_read.py** → `rsk_rt`, `RangeQxList`, `RangeQxCode`, `RangeQxInfo`
- **lapse.py** → lapse assumption keys and rate mappings
- **skew.py** → skewness adjustment values

### Key Patterns

- Heavy use of numpy vectorization (`np.select`, `np.where`, `np.array`) for batch calculations
- Composite lookup keys constructed with `|` and `^` separators (e.g., `RSK_RT_CD^REVI_YM^DIV_VAL1^...^AGE`)
- Modules import each other in a chain: `conn → query_manager → timing3 → qx_read → ...`
- Database migration scripts use batch processing (batch_size=100000) with type mapping from SQLite to PostgreSQL types

## Linting

Qodana (JetBrains) is configured via `qodana.yaml` with the `qodana.starter` profile and `jetbrains/qodana-python:2024.3` linter.
