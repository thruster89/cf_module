# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

- 모든 응답은 한국어로 작성할 것

## Project Overview

보험 계리 Cash Flow 프로젝션 엔진. 보험 계약(Model Point)과 가정(위험률, 해약률, 왜도 등)을 로딩하여 IFRS17/K-ICS/Pricing 산출물을 생성한다. 한국 보험 도메인 용어를 사용한다.

## Key Dependencies

- Python 3, numpy (핵심 계산), pandas (CSV/호환용)
- duckdb (신규 DB 엔진, `pip install duckdb`) — 컬럼 기반 스캔, fetchnumpy() 지원
- sqlite3 (built-in, 레거시 DB)
- psycopg2 (PostgreSQL 마이그레이션, optional)
- oracledb (Oracle 마이그레이션, optional)

No requirements.txt exists. No formal package manager or build system is configured.

## Running

```bash
# 메인 파이프라인 (샘플 데이터)
python -m cf_module.main

# 샘플 모드
python -m cf_module.main --sample 500

# IFRS17만 실행
python -m cf_module.main --target ifrs17

# DuckDB 연결
python -m cf_module.main --db-path path/to/db.duckdb --db-type duckdb

# 배치 분할 실행
python -m cf_module.main --chunk-size 5000 --workers 4

# 디버그 모드 (단건, 중간테이블 CSV 출력)
python -m cf_module.main --debug

# 레거시 모듈 (standalone)
python test.py
python timing3.py / qx_read.py / lapse.py / skew.py
```

## Architecture

### Package Structure

```
cf_module/
├── main.py              # CLI 진입점, 파이프라인 오케스트레이션
├── config.py            # CFConfig, DBConfig, ContractParams 등 전역 설정
├── io/
│   ├── reader.py        # DataReader: SQLite/DuckDB/CSV 통합 리더
│   └── writer.py        # DataWriter: CSV/Excel/DB 출력
├── data/
│   ├── model_point.py   # ModelPointSet 로딩/검증/정규화 (numpy 기반)
│   ├── assumptions.py   # AssumptionSet/MortalityTable/LapseTable 등 가정 로딩
│   ├── assm_key_builder.py  # 복합키 구축 엔진 (해지율/스큐/BEPRD)
│   └── pre_resolve.py   # 가정 사전 해석 (배치 병렬)
├── calc/
│   ├── timing.py        # 시간축 생성 (경과월, 나이, 납입기간)
│   ├── decrement.py     # 사망/탈퇴 감소율 적용
│   ├── benefit.py       # 급여 계산
│   ├── premium.py       # 보험료 계산
│   ├── expense.py       # 사업비 계산
│   ├── discount.py      # 할인율 계산
│   └── reserve.py       # 준비금 계산
├── projection/
│   ├── projector.py     # 단건 MP 프로젝션 (핵심)
│   └── batch.py         # 배치 프로젝션 (ThreadPoolExecutor 병렬)
├── output/
│   ├── ifrs17.py        # IFRS17 산출 (BEL/RA/CSM)
│   ├── kics.py          # K-ICS 산출 (지급여력)
│   └── pricing.py       # Pricing 산출
└── utils/
    └── logger.py        # 로깅 설정
```

### Data Flow

```
config.py (CFConfig) + queries/*.sql (개별 SQL 파일, named parameter)
    → reader.py (DataReader: fetch_numpy / fetch_data)
    → model_point.py (numpy dict → ModelPointSet)
    → assumptions.py (numpy dict → AssumptionSet)
    → assm_key_builder.py (복합키 구축)
    → projector.py (CF 프로젝션)
    → output/ (IFRS17, K-ICS, Pricing)
```

### Database Layer

- **reader.py** — `DataReader` 클래스: SQLite/DuckDB 통합, 커넥션 캐싱
  - `fetch_numpy(query_name, params)` → `dict[str, np.ndarray]` (DuckDB 네이티브, pandas 우회)
  - `fetch_data(query_name, params)` → `pd.DataFrame` (호환용)
  - `fetch_arrow(query_name, params)` → `pyarrow.Table` (DuckDB 전용)
  - DuckDB `_execute_duckdb`: `fetchnumpy()` → `pd.DataFrame()` (블록 통합 생략)
  - named parameter 지원: `:name` → SQLite 네이티브, DuckDB `$N` 자동 변환
- **queries/** — 개별 `.sql` 파일로 쿼리 관리. 파일명 = 쿼리 이름. named parameter(`:name`) 사용
- **config.py** — `DBConfig(db_type, path)`: db_type은 `"duckdb"` 또는 `"sqlite"`
  - `ContractParams.base_params` → `{"infrc_seq", "idno_start", "idno_end"}` dict
  - `ContractParams.assm_params` → base_params + `assm_ym` (가정 쿼리용)

### Data Loading (성능 최적화)

Model Point와 가정 데이터는 `fetch_numpy()` 기반으로 로딩한다:

- **model_point.py**: DB 경로에서 `fetch_numpy()` → numpy dict → 정규화/검증/타입변환 → `ModelPointSet`
  - `_normalize_numpy_keys()`: COLUMN_MAPPING 기반 키 변환
  - `_convert_types_numpy()`: `_to_int32_safe()`, `_to_float64_safe()`로 안전한 타입 변환
  - DataFrame은 backward compat용으로 numpy dict에서 구축 (zero-copy)
  - CSV 경로는 기존 DataFrame 방식 유지 (`_build_mp_from_df()`)
- **assumptions.py**: 모든 로더가 `fetch_numpy()` 사용
  - lapse/skew/beprd: DataFrame 완전 우회, numpy 직접 처리
  - mortality: `fetch_numpy()` → `pd.DataFrame()` (MortalityKeyBuilder 호환)
  - `_fill_none_str()`: numpy 배열 None → "" 변환

### Key Patterns

- numpy 벡터화 (`np.select`, `np.where`, `np.column_stack`) 기반 배치 계산
- 복합 조회 키: `|` (해약률/왜도) 및 `^` (위험률) 구분자 (예: `RSK_RT_CD^REVI_YM^DIV_VAL1^...^AGE`)
- DuckDB `fetchnumpy()` → numpy dict 직접 처리로 pandas 중간단계 제거
- 배치 프로젝션: `ThreadPoolExecutor`, MP를 chunk 단위로 분할 병렬 처리

## Linting

Qodana (JetBrains) is configured via `qodana.yaml` with the `qodana.starter` profile and `jetbrains/qodana-python:2024.3` linter.
