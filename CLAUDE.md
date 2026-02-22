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

# 단건 end-to-end 테스트 (DB 필요)
python test_single_contract.py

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

queries/                 # 개별 SQL 파일 (파일명 = 쿼리 이름, named parameter)
├── II_INFRC.sql         # MP 범위 로딩 (WHERE INFRC_IDNO BETWEEN :idno_start AND :idno_end)
├── II_INFRC_SINGLE.sql  # MP 단건 로딩 (WHERE INFRC_IDNO = :infrc_idno)
├── II_RSVAMT_BAS.sql    # 준비금(V) 테이블
├── IR_RSKRT_CHR.sql     # 위험률 특성 (CTE + UNION ALL로 리비전 최적 선택)
├── IR_RSKRT_VAL.sql     # 위험률 값
├── IP_R_RSKRT_C.sql     # 상품-위험률 매핑
├── IA_T_TRMNAT_RT.sql   # 해약률 원시 데이터
├── IA_T_SKEW.sql        # 왜도 원시 데이터
├── IA_R_BEPRD_DEFRY_RT.sql  # 경과년도별 지급률
├── IA_M_ASSM_DRIV.sql   # 가정 드라이버 설정
├── IA_M_ETC_ASSM_KEY.sql    # ETC 키 매핑 (WHERE :assm_kdcd, :assm_file_id)
├── IA_M_PROD_GRP.sql    # 상품그룹 매핑 (WHERE :assm_kdcd, :assm_file_id, :prod_cd)
├── IA_M_RSK_CAT.sql     # 위험 카테고리
├── EXE_ASSM_GRP_I.sql   # 가정그룹 실행 설정 (WHERE :assm_grp_id)
├── EXE_SETUP_I.sql      # 실행 설정
└── MD_ASSM_KDCD.sql     # 가정종류코드 마스터

conn.py                  # 레거시 접속 설정 (DB 경로, 파라미터 상수)
test_single_contract.py  # 단건 end-to-end 테스트 스크립트
```

### Data Flow

```
config.py (CFConfig) + queries/*.sql (개별 SQL 파일, named parameter)
    → reader.py (DataReader: load_queries → fetch_numpy / fetch_data)
    → model_point.py (numpy dict → 정규화/검증/타입변환 → ModelPointSet)
    → assumptions.py (numpy dict → AssumptionSet)
    → assm_key_builder.py (복합키 구축: 드라이버 해석 → 상품그룹 매핑 → ETC 키 → 복합키 조합)
    → pre_resolve.py (배치 전 키 구축 + 매칭 1회 수행 → PreResolvedRates)
    → projector.py (CF 프로젝션)
    → output/ (IFRS17, K-ICS, Pricing)
```

### Database Layer

- **reader.py** — `DataReader` 클래스: SQLite/DuckDB 통합, 커넥션 캐싱
  - `load_queries(path)`: 디렉터리이면 `*.sql` 개별 로딩, JSON이면 레거시 호환 로딩
  - `fetch_numpy(query_name, params)` → `dict[str, np.ndarray]` (DuckDB 네이티브, pandas 우회)
  - `fetch_data(query_name, params)` → `pd.DataFrame` (호환용)
  - `fetch_arrow(query_name, params)` → `pyarrow.Table` (DuckDB 전용)
  - `fetch_chunk(query_name, params, limit, offset)` → `pd.DataFrame` (청크 단위 조회)
  - `fetch_count(query_name, params)` → `int` (결과 건수 조회)
  - DuckDB `_execute_duckdb`: `fetchnumpy()` → `pd.DataFrame()` (블록 통합 생략)
  - named parameter 변환: `:name` → SQLite 네이티브 (dict 전달), DuckDB `$N` 위치 기반 (list 전달, 동일 이름은 같은 인덱스 재사용)
- **queries/** — 개별 `.sql` 파일로 쿼리 관리. 파일명(확장자 제외) = 쿼리 이름. named parameter(`:name`) 사용
  - `II_INFRC.sql`: range 기반 MP 로딩 (`WHERE INFRC_IDNO BETWEEN :idno_start AND :idno_end`)
  - `II_INFRC_SINGLE.sql`: 단건 MP 로딩 (`WHERE INFRC_IDNO = :infrc_idno`)
  - `IR_RSKRT_CHR.sql`: CTE + UNION ALL로 `:assm_ym` 기준 리비전 최적 선택
  - 파라미터가 없는 쿼리 (마스터 테이블): `SELECT * FROM 테이블명`
- **config.py** — `DBConfig(db_type, path)`: db_type은 `"duckdb"`, `"sqlite"`, `"csv"`
  - `CFConfig.queries_path`: 쿼리 경로 (기본: `"queries"` 디렉터리)
  - `ContractParams.base_params` → `{"infrc_seq", "idno_start", "idno_end"}` dict
  - `ContractParams.assm_params` → base_params + `assm_ym` (가정 쿼리용)

### Data Loading (성능 최적화)

Model Point와 가정 데이터는 `fetch_numpy()` 기반으로 로딩한다:

- **model_point.py**: DB 경로에서 `fetch_numpy()` → numpy dict → 정규화/검증/타입변환 → `ModelPointSet`
  - `_normalize_numpy_keys()`: COLUMN_MAPPING 기반 키 변환 (중복 매핑 방지, 매핑 외 키 보존)
  - `_convert_types_numpy()`: `_to_int32_safe()`, `_to_float64_safe()`로 안전한 타입 변환
  - DataFrame은 backward compat용으로 numpy dict에서 구축 (zero-copy)
  - CSV 경로는 기존 DataFrame 방식 유지 (`_build_mp_from_df()`)
  - `ModelPointSet.assm_div_vals`: (n_points, 15) ASSM_DIV_VAL1~15 — 가정 키 생성에 사용
  - `ModelPointSet.rsk_rt_div_vals`: (n_points, 10) RSK_RT_DIV_VAL1~10 — 위험률 키 생성에 사용
- **assumptions.py**: 모든 로더가 `fetch_numpy()` 사용
  - lapse/skew/beprd: DataFrame 완전 우회, numpy 직접 처리
  - mortality: `fetch_numpy()` → `pd.DataFrame()` (MortalityKeyBuilder 호환)
  - `_fill_none_str()`: numpy 배열 None → "" 변환
  - 준비금: `vend_rsvamt1~120` 컬럼 → (n_points, 120) 배열, mp_id 기준 정렬

### Assumption Key Building (가정 키 구축)

- **assm_key_builder.py** — `AssumptionKeyBuilder` 클래스: 9단계 드라이버 패턴
  1. `MD_ASSM_KDCD`에서 ASSM_KDCD 결정
  2. `EXE_ASSM_GRP_I`에서 ASSM_FILE_ID 결정
  3. `IA_M_ASSM_DRIV`에서 드라이버 설정 추출
  4. `IA_M_ETC_ASSM_KEY`에서 ETC 키 매핑
  5. `IA_M_PROD_GRP`에서 상품그룹 매핑
  6. 드라이버 로직 (0=`^`, 1=매핑, 2=유지) 적용
  7. `|` 구분자로 최종키 조합
  - `ASSM_TYPE_CONFIG`: 해지율/스큐/경과년도별지급률별 설정 (file_id_col, n_key_cols, has_pay_type, has_rsk_key)
- **MortalityKeyBuilder**: 위험률 전용 키 빌더
  - `RSK_RT_DIV_VAL_DEF_CD` → `RSK_RT_DIV_VAL` 인덱스 매핑
  - S 타입(고정): 키 매칭 후 단일 위험률, A 타입(연령별): 키+연령별 위험률 매칭
- **pre_resolve.py** — `PreResolvedRates`: 배치 전 키 구축 + 매칭 1회 수행
  - pickle 가능 (순수 numpy, reader 불필요) → ProcessPoolExecutor 병렬 처리
  - `slice(start, end)`: 청크 분할용 슬라이싱 (beprd_rates는 공유)

### Key Patterns

- numpy 벡터화 (`np.select`, `np.where`, `np.column_stack`) 기반 배치 계산
- 복합 조회 키: `|` (해약률/왜도/BEPRD) 및 `^` (위험률) 구분자
  - 해약률/스큐 키: `FILE_ID|PROD_KEY|ETC_KEY[|PAY_TYPE]`
  - BEPRD 키: `FILE_ID|RSK_KEY|PROD_KEY|ETC_KEY`
  - 위험률 키: `RSK_RT_CD^REVI_YM^DIV_VAL1^...^DIV_VAL10[^AGE]`
- DuckDB `fetchnumpy()` → numpy dict 직접 처리로 pandas 중간단계 제거
- 배치 프로젝션: `ThreadPoolExecutor`, MP를 chunk 단위로 분할 병렬 처리
- unique 키 기준 배치 매칭: `np.unique(keys, return_inverse=True)`로 동일 키 MP들은 1회만 매칭

## Linting

Qodana (JetBrains) is configured via `qodana.yaml` with the `qodana.starter` profile and `jetbrains/qodana-python:2024.3` linter.
