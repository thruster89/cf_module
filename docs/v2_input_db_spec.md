# v2 입력 DB 데이터 정의서

## 개요

CF 프로젝션 엔진(v2)이 직접 읽는 DuckDB/SQLite 입력 DB 구조.
ETL 변환 없이, 이 구조 그대로 엔진에 투입된다.

---

## 테이블 구조도

```
groups ◄─────────── contracts
  │                   (개별: age, term, premium)
  │
  ├──► group_risks ──► risks ──► mortality_rates
  │     (탈퇴 플래그)    (메타)     (연령별 율 값)
  │
  ├──► lapse_rates
  │     (경과월별 해지율)
  │
  ├──► skew_factors
  │     (경과월별 스큐)
  │
  ├──► beprd_rates        ← 필요시
  │     (경과월별 지급률)
  │
  ├──► reserves           ← 필요시
  │     (경과연도별 준비금)
  │
  └──► interest_rates     ← 필요시
        (금리 커브)
```

---

## 1. groups — 계산 그룹 정의

**역할**: 같은 가정(위험률 세트, 해지율, 스큐)을 공유하는 계약의 묶음.
엔진은 그룹 단위로 가정을 1번 로드하고, 그룹 내 N건을 벡터 연산한다.

**그룹 분할 기준**: 아래 중 하나라도 다르면 별도 그룹.
- 적용 위험률 세트 (variant key 목록)
- 각 위험률의 탈퇴 플래그 (rsv/bnft/pay)
- 해지율 테이블
- 스큐 테이블

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| group_id | TEXT | ✓ | ✓ | 그룹 식별자. 자유 형식. 예: `'GRP01_M_1'` |
| description | TEXT | | | 설명. 예: `'남성 1급 종신보험'` |

**행 수 기준**: 상품그룹 × 성별 × 상해급수 등 구분자 조합 수.

```sql
-- 예시
INSERT INTO groups VALUES ('GRP01_M_1', '남성 1급 종신보험');
INSERT INTO groups VALUES ('GRP01_F_1', '여성 1급 종신보험');
INSERT INTO groups VALUES ('GRP02_M_1', '남성 1급 정기보험');
```

---

## 2. contracts — 개별 계약

**역할**: 프로젝션 대상 계약. 그룹 내에서 다른 값(연령, 기간, 보험료)만 저장.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| contract_id | INTEGER | ✓ | ✓ | 계약 고유 ID |
| group_id | TEXT | | ✓ | → groups.group_id |
| entry_age | INTEGER | | ✓ | 가입연령 (세) |
| bterm | INTEGER | | ✓ | 보장기간 (년) |
| pterm | INTEGER | | ✓ | 납입기간 (년) |
| elapsed_months | INTEGER | | ✓ | 기준일 기준 경과월 |
| premium | REAL | | | 보험료 (default 0) |
| sum_assured | REAL | | | 보험가입금액 (default 0) |

**제약조건**:
- 같은 group_id 내 모든 계약은 동일한 위험률 세트 + 해지율 + 스큐 사용
- 다른 것: entry_age, bterm, pterm, elapsed_months, premium, sum_assured

```sql
-- 예시: 같은 그룹 내 3건 (age/term만 다름)
INSERT INTO contracts VALUES (760397, 'GRP01_M_1', 35, 20, 15, 60, 50000, 100000000);
INSERT INTO contracts VALUES (760398, 'GRP01_M_1', 40, 20, 15, 60, 55000, 100000000);
INSERT INTO contracts VALUES (760399, 'GRP01_M_1', 28, 30, 20, 60, 42000, 100000000);
```

---

## 3. risks — 위험률 메타

**역할**: 위험률코드별 속성. C행렬 구축과 월변환 방식 결정에 사용.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| risk_cd | TEXT | ✓ | ✓ | variant key. 예: `'111018^M^1'` |
| base_cd | TEXT | | ✓ | 원본 위험률코드. 예: `'111018'` |
| risk_name | TEXT | | | 위험률명. 예: `'사망'` |
| chr_cd | TEXT | | ✓ | `'A'` = 연령별, `'S'` = 단일률 |
| is_death | INTEGER | | ✓ | `1` = 사망위험, `0` = 비사망 |
| risk_group | TEXT | | | 동일위험그룹 번호. C행렬에서 같은 그룹끼리 Cij=0 |
| mm_trf_way | INTEGER | | | 월변환 방식. `1` = 1-(1-q)^(1/12), `2` = q/12. default 1 |

**variant key 규칙**:
- 형식: `base_cd^구분값1^구분값2^...` (trailing empty 생략)
- 같은 base_cd라도 구분값이 다르면 별도 행 (다른 율 테이블)
- 예: `'111018^M^1'` (남성 1급), `'111018^F^1'` (여성 1급)
- 구분값이 없으면 base_cd만 사용: `'111018'`

**C행렬 관련 컬럼 설명**:
- `is_death`: 사망위험이면 C행렬에서 해당 **열** 전체 = 0
- `risk_group`: 같은 그룹이면 C행렬에서 해당 **셀** = 0

```sql
-- 예시
-- risk_cd           base_cd  name       chr  death  grp   mm
INSERT INTO risks VALUES ('111018^M^1','111018','사망',     'A', 1, 'G1', 1);
INSERT INTO risks VALUES ('212015^M^1','212015','장해80',   'A', 0, 'G2', 1);
INSERT INTO risks VALUES ('241208^M^1','241208','뇌출혈',   'S', 0, 'G3', 2);
INSERT INTO risks VALUES ('121108^M^1','121108','암진단',   'A', 0, 'G3', 1);  -- ← G3 동일그룹
INSERT INTO risks VALUES ('241171^M^1','241171','급성심근', 'S', 0, 'G4', 2);
INSERT INTO risks VALUES ('211024^M^1','211024','재해장해', 'A', 0, 'G5', 1);
INSERT INTO risks VALUES ('221139^M^1','221139','수술급여', 'A', 0, 'G6', 1);
```

---

## 4. group_risks — 그룹-위험률 매핑 + 탈퇴 플래그

**역할**: 각 그룹에 어떤 위험률이 붙고, 각각 어떤 탈퇴에 기여하는지 정의.
C행렬의 행 구성과 exit 마스크를 결정한다.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| group_id | TEXT | ✓ | ✓ | → groups.group_id |
| risk_cd | TEXT | ✓ | ✓ | → risks.risk_cd |
| is_exit_rsv | INTEGER | | | `1` = 준비금 탈퇴에 기여. default 0 |
| is_exit_bnft | INTEGER | | | `1` = 급부 탈퇴에 기여. default 0 |
| is_exit_pay | INTEGER | | | `1` = 납면 탈퇴에 기여. default 0 |

**탈퇴 분류 규칙**:
```
CTR exit (유지자 탈퇴) = is_exit_rsv=1 OR is_exit_bnft=1
PAY exit (납입자 탈퇴) = is_exit_rsv=1 OR is_exit_bnft=1 OR is_exit_pay=1
```

| 예시 | rsv | bnft | pay | CTR exit? | PAY exit? |
|------|:---:|:----:|:---:|:---------:|:---------:|
| 111018^M^1 사망 | 0 | 1 | 0 | YES | YES |
| 212015^M^1 장해 | 1 | 0 | 0 | YES | YES |
| 241208^M^1 뇌출혈 | 0 | 0 | 1 | no | YES |
| 121108^M^1 암진단 | 0 | 0 | 1 | no | YES |

```sql
-- 예시
--                          group_id       risk_cd        rsv bnft pay
INSERT INTO group_risks VALUES ('GRP01_M_1', '111018^M^1',  0,  1,  0);
INSERT INTO group_risks VALUES ('GRP01_M_1', '212015^M^1',  1,  0,  0);
INSERT INTO group_risks VALUES ('GRP01_M_1', '241208^M^1',  0,  0,  1);
INSERT INTO group_risks VALUES ('GRP01_M_1', '121108^M^1',  0,  0,  1);
INSERT INTO group_risks VALUES ('GRP01_M_1', '241171^M^1',  0,  0,  1);
INSERT INTO group_risks VALUES ('GRP01_M_1', '211024^M^1',  0,  0,  1);
INSERT INTO group_risks VALUES ('GRP01_M_1', '221139^M^1',  0,  0,  1);
```

**행 수**: 그룹당 위험률 수. 위 예시는 7행.

---

## 5. mortality_rates — 위험률 값

**역할**: variant key별 전체 연령 율 테이블. 엔진이 entry_age+t 로 인덱싱.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| risk_cd | TEXT | ✓ | ✓ | → risks.risk_cd |
| age | INTEGER | ✓ | ✓ | A타입: `0`~`110` (실제연령), S타입: `-1` |
| rate | REAL | | ✓ | **연간** 위험률 (월변환은 엔진이 수행) |

**A타입 (연령별)**: 0세~최대연령까지 전 연령 행 필요.
**S타입 (단일률)**: age=-1 로 1행만.

```sql
-- A타입 예시 (111018^M^1: 사망률)
INSERT INTO mortality_rates VALUES ('111018^M^1',  0, 0.000050);
INSERT INTO mortality_rates VALUES ('111018^M^1',  1, 0.000045);
INSERT INTO mortality_rates VALUES ('111018^M^1',  2, 0.000040);
-- ...
INSERT INTO mortality_rates VALUES ('111018^M^1', 30, 0.000850);
INSERT INTO mortality_rates VALUES ('111018^M^1', 31, 0.000920);
-- ...
INSERT INTO mortality_rates VALUES ('111018^M^1',110, 0.999000);

-- S타입 예시 (241208^M^1: 뇌출혈, 단일률)
INSERT INTO mortality_rates VALUES ('241208^M^1', -1, 0.001500);
INSERT INTO mortality_rates VALUES ('241171^M^1', -1, 0.000800);
```

**행 수 기준**:
| 타입 | 행 수 / variant key |
|------|---------------------|
| A타입 (0~110세) | 111행 |
| A타입 (20~80세만 유효) | 61행 (필요 범위만 가능) |
| S타입 | 1행 |

**참고**: rate는 **연간** 기준. 엔진이 아래 월변환을 자동 수행:
- mm_trf_way=1: `qx_monthly = 1 - (1 - qx_annual)^(1/12)`
- mm_trf_way=2: `qx_monthly = qx_annual / 12`

---

## 6. lapse_rates — 해지율

**역할**: 그룹별 경과월별 해지율. 납입중/납입후 구분.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| group_id | TEXT | ✓ | ✓ | → groups.group_id |
| pay_phase | TEXT | ✓ | ✓ | `'paying'` = 납입중, `'paidup'` = 납입후 |
| duration | INTEGER | ✓ | ✓ | 경과월 (1-based) |
| rate | REAL | | ✓ | 해지율 (월간) |

**경과월 산정**: 계약체결월부터 기산. 1월 = 첫 달.

**데이터 범위**: 보장기간 × 12개월분 필요.
누락된 경과월은 rate=0으로 처리.

```sql
-- 예시: 납입중 (경과 1~180월)
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paying',   1, 0.0800);
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paying',   2, 0.0700);
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paying',   3, 0.0600);
-- ...
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paying', 180, 0.0100);

-- 납입후 (경과 181~240월)
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paidup', 181, 0.0300);
INSERT INTO lapse_rates VALUES ('GRP01_M_1', 'paidup', 182, 0.0280);
-- ...
```

**행 수 기준**: 그룹당 약 보장기간×12 × 2 (paying/paidup).
20년 보장 = 240월 × 2 = ~480행.

---

## 7. skew_factors — 스큐 보정계수

**역할**: 해지율에 곱하는 경과월별 보정계수. wx_adjusted = wx × skew.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| group_id | TEXT | ✓ | ✓ | → groups.group_id |
| duration | INTEGER | ✓ | ✓ | 경과월 (1-based) |
| factor | REAL | | ✓ | 보정계수. 1.0 = 보정 없음 |

**누락된 경과월은 factor=1.0 (보정 없음)으로 처리.**
스큐가 없는 그룹은 이 테이블에 행을 넣지 않아도 됨.

```sql
-- 예시: 초기 경과에서 해지율 상향 보정
INSERT INTO skew_factors VALUES ('GRP01_M_1',  1, 1.20);  -- 20% 상향
INSERT INTO skew_factors VALUES ('GRP01_M_1',  2, 1.15);
INSERT INTO skew_factors VALUES ('GRP01_M_1',  3, 1.10);
INSERT INTO skew_factors VALUES ('GRP01_M_1',  4, 1.05);
INSERT INTO skew_factors VALUES ('GRP01_M_1',  5, 1.00);  -- 5월부터 보정 없음
```

---

## 확장 테이블 (필요시)

### 8. beprd_rates — 경과별 지급률

**역할**: 특정 위험률의 경과에 따른 지급률 보정. qx_adjusted = qx × beprd.

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| group_id | TEXT | ✓ | ✓ | → groups.group_id |
| risk_cd | TEXT | ✓ | ✓ | → risks.risk_cd |
| duration | INTEGER | ✓ | ✓ | 경과월 (1-based) |
| rate | REAL | | ✓ | 지급률. default 1.0 |

누락된 경과월은 rate=1.0 (전액 지급)으로 처리.
BEPRD가 없는 위험률은 행을 넣지 않아도 됨.

### 9. reserves — 준비금

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| contract_id | INTEGER | ✓ | ✓ | → contracts.contract_id |
| duration_year | INTEGER | ✓ | ✓ | 경과연도 (1-based) |
| amount | REAL | | ✓ | 준비금액 |

### 10. interest_rates — 금리 커브

| 컬럼 | 타입 | PK | 필수 | 설명 |
|------|------|:--:|:----:|------|
| curve_id | TEXT | ✓ | ✓ | `'BASE'`, `'KICS_UP'` 등 |
| term_month | INTEGER | ✓ | ✓ | 잔존만기 (월) |
| spot_rate | REAL | | ✓ | 현물금리 |

---

## 행 수 가이드 (760397 1건 기준)

| 테이블 | 행 수 | 산정 근거 |
|--------|------:|----------|
| groups | 1 | 그룹 1개 |
| contracts | 1 | 계약 1건 |
| risks | 7 | variant key 7개 |
| group_risks | 7 | 그룹 × 위험률 |
| mortality_rates | 557 | A타입 5개×111 + S타입 2개×1 |
| lapse_rates | 480 | 240월 × 2 (paying/paidup) |
| skew_factors | 5~240 | 보정 필요 구간만 |

## 행 수 가이드 (1만건, 3개 그룹 기준)

| 테이블 | 행 수 | 산정 근거 |
|--------|------:|----------|
| groups | 3 | |
| contracts | 10,000 | |
| risks | 21 | 7 × 3그룹 (공유 가능하면 더 적음) |
| group_risks | 21 | 7 × 3 |
| mortality_rates | ~1,700 | 그룹별 ~557 |
| lapse_rates | ~1,440 | 그룹별 ~480 |
| skew_factors | ~15 | 그룹별 ~5 |

**참고**: risks와 mortality_rates는 그룹간 공유 가능.
GRP01_M_1과 GRP02_M_1이 같은 `'111018^M^1'` 위험률을 쓰면 rates 중복 불필요.

---

## 검증 체크리스트

데이터 투입 전 확인사항:

- [ ] 같은 group_id 내 모든 계약이 동일 위험률 세트를 사용하는가?
- [ ] group_risks의 risk_cd가 risks 테이블에 존재하는가?
- [ ] A타입 위험률의 mortality_rates에 필요 연령 범위가 커버되는가?
      (min_entry_age ~ max_entry_age + max_bterm 범위)
- [ ] S타입 위험률의 mortality_rates에 age=-1 행이 있는가?
- [ ] lapse_rates에 max(bterm)×12 월까지 데이터가 있는가?
- [ ] mortality_rates.rate는 **연간** 기준인가? (월간 아님)
- [ ] C행렬 관련: risks.risk_group이 올바르게 설정되었는가?
      (같은 그룹 내 위험률끼리 중복제거 제외)
