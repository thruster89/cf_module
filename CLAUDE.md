# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

- 모든 응답은 한국어로 작성할 것

## Project Overview

보험 Cash Flow 프로젝션 엔진. SQLite DB에서 보험상품 가정을 추출하고, 계리 계산(사망률, 해약률, 스큐, 중복제거 위험률)을 수행하여 CF를 산출한다.

## Key Dependencies

- Python 3, pandas, numpy (core)
- sqlite3 (built-in, primary database)

## Running

```bash
# 단건 테스트 (기본 IDNO=8833)
python test_single_contract.py

# 특정 계약 테스트
python test_single_contract.py --idno 760397

# 메인 파이프라인
python -m cf_module.main --sample 500
```

## Architecture (ver1.1)

### Data Flow

```
CFConfig (config.py)
  → DataReader (io/reader.py) + queries/*.sql (60개 개별 SQL)
    → ModelPointSet (data/model_point.py)         ← II_INFRC
    → AssumptionLoader (data/assumptions.py)      ← IR_RSKRT_*, IA_*, IP_R_*
      → AssumptionKeyBuilder (data/assm_key_builder.py)  ← 복합키 매칭
    → TimingResult (calc/timing.py)
    → DecrementResult (calc/decrement.py)         ← 중복제거 위험률
    → run_projection (projection/projector.py)    ← CF 산출
```

### Key Modules

| 모듈 | 역할 |
|------|------|
| `config.py` | CFConfig, RunsetParams, DBConfig 등 설정 |
| `io/reader.py` | DataReader — sqlite3/DuckDB, named params (:name) |
| `data/model_point.py` | MP 로딩 (II_INFRC) |
| `data/assumptions.py` | 가정 로딩: MortalityTable, LapseTable, SkewTable + 중복제거 메타 |
| `data/assm_key_builder.py` | 복합키 빌더 (위험률, 해지율, 스큐, BEPRD) |
| `calc/timing.py` | 시간축: duration, age, is_in_force |
| `calc/decrement.py` | 탈퇴율: qx/wx 매핑 + 중복제거 + tpx 산출 |
| `projection/projector.py` | 8단계 프로젝션 (timing→decrement→premium→benefit→expense→reserve→discount→PV) |

### 중복제거 위험률 (calc/decrement.py)

**공식**: `q'ᵢ = qᵢ × (1 - Σⱼ(qⱼ × Cᵢⱼ) / 2)`

C행렬 조건 (Cᵢⱼ = 0):
1. 자기자신 (i = j)
2. 동일위험그룹 (RSK_GRP_NO 동일)
3. j가 사망위험 (DEAD_RT_DVCD = 0)

**DB 메타데이터 출처**:
- `IR_RSKRT_CHR` → DEAD_RT_DVCD (0=사망, 1=비사망)
- `IP_R_RSKRT_C` → RSK_GRP_NO (동일위험그룹)
- `IP_R_COV_RSKRT_C` → RSVAMT_DEFRY_DRPO_RSKRT_YN (준비금탈퇴), PYEXSP_DRPO_RSKRT_YN (납입면제탈퇴)
- `IP_R_BNFT_RSKRT_C` → BNFT_DRPO_RSKRT_YN (급부탈퇴)

**탈퇴 위험률 분류**:
- CTR (유지자): is_exit = RSVAMT_YN | BNFT_YN
- PAY (납입자): is_exit = RSVAMT_YN | BNFT_YN | PYEXSP_YN ← **미구현**

### queries/ 디렉토리

60개 `.sql` 파일. `:named` 파라미터 스타일. DataReader가 디렉토리에서 자동 로딩.

### 검증 데이터

- `PROJ_O2.vdb` (프로젝트 루트): INFRC_IDNO=760397 기대값
  - OD_RSK_RT, OD_LAPSE_RT, OD_TBL_MN (CTR_* / PAY_* 컬럼)
- DB: `C:\Users\thrus\Downloads\VSOLN2\VSOLN2.vdb`

## Current Status (ver1.1)

### 완료

- [x] queries.json → queries/ 마이그레이션 (60개 SQL)
- [x] DataReader: 디렉토리 로딩 + named params + DuckDB
- [x] ContractParams → RunsetParams 리네이밍
- [x] 위험률 DB키매칭: MortalityKeyBuilder + BEPRD + 월변환
- [x] 해약률 DB키매칭: AssumptionKeyBuilder + 납입기간/납입후
- [x] 스큐 DB키매칭
- [x] CTR 중복제거 위험률 (RSVAMT + BNFT)
- [x] CTR tpx (유지자수) 검증: 8833, 760397 모두 PROJ_O2.vdb 일치
- [x] pyexsp_drpo_yn 로딩 (IP_R_COV_RSKRT_C에서)
- [x] DEBUG 로깅 (timing, decrement, assumptions, projector)
- [x] test_single_contract.py --idno 인자

### 미구현 (다음 작업)

- [ ] **PAY 중복제거 + 납입자수(pay_tpx)**: is_exit_pay = RSVAMT | BNFT | PYEXSP로 2차 _calc_dedup_rates 호출, DecrementResult에 pay_tpx/pay_wx/pay_qx 추가
- [ ] **debug CSV**: 중복제거 전/후 위험률코드별 비교 CSV 출력 (02b_dedup_detail.csv)
- [ ] PAY 결과 검증: PROJ_O2.vdb PAY_* 컬럼 대비 (PAY_TRMNAT_RT=0.006324, PYEXSP_DRPO_RSKRT=0.001043 등)

### PAY 구현 참고사항

760397 계약 기준:
- 7개 위험률코드 중 CTR exit: 2개 (111018-BNFT, 212015-RSVAMT)
- PAY exit: 7개 전부 (PYEXSP 5개 추가: 241208, 121108, 241171, 211024, 221139)
- PAY C행렬: 8×8 (wx + 7 risks), CTR보다 큰 adjustment → pay_tpx < ctr_tpx
- 기대값: PAY_TRMNAT_RT=0.0063239731, PYEXSP_DRPO_RSKRT=0.0010430155, PAY_TRME(t=1)=0.9925024849
