# cf_module 파이썬 문법 교육 가이드

> **대상**: 파이썬 중급 학습자
> **목적**: `cf_module` (보험 Cash Flow 프로젝션 엔진) 코드를 실제 예시로 삼아 파이썬 핵심 문법 패턴을 학습한다.

---

## 목차

1. [패키지 구조와 모듈 시스템](#1-패키지-구조와-모듈-시스템)
2. [데이터클래스 (@dataclass)](#2-데이터클래스-dataclass)
3. [타입 힌트 (Type Hints)](#3-타입-힌트-type-hints)
4. [프로퍼티 (@property)](#4-프로퍼티-property)
5. [컨텍스트 매니저 (__enter__ / __exit__)](#5-컨텍스트-매니저-enter--exit)
6. [딕셔너리 고급 패턴](#6-딕셔너리-고급-패턴)
7. [리스트 컴프리헨션과 제너레이터](#7-리스트-컴프리헨션과-제너레이터)
8. [함수 설계 패턴](#8-함수-설계-패턴)
9. [numpy 벡터화 핵심 패턴](#9-numpy-벡터화-핵심-패턴)
10. [예외 처리](#10-예외-처리)
11. [병렬 처리 (concurrent.futures)](#11-병렬-처리-concurrentfutures)
12. [CLI 인자 파싱 (argparse)](#12-cli-인자-파싱-argparse)
13. [로깅 패턴](#13-로깅-패턴)
14. [파일 경로 (pathlib)](#14-파일-경로-pathlib)
15. [정규표현식 (re)](#15-정규표현식-re)
16. [데이터 흐름 전체 조감도](#16-데이터-흐름-전체-조감도)

---

## 1. 패키지 구조와 모듈 시스템

### 1-1. 패키지 디렉터리 구조

파이썬 **패키지**는 `__init__.py` 파일이 있는 디렉터리다.

```
cf_module/               ← 최상위 패키지
├── __init__.py
├── main.py
├── config.py
├── io/                  ← 서브패키지
│   ├── __init__.py
│   └── reader.py
├── data/
│   ├── __init__.py
│   └── model_point.py
└── calc/
    ├── __init__.py
    └── timing.py
```

`__init__.py`가 없으면 일반 폴더로 인식되어 import가 불가능하다.

---

### 1-2. import 방식 3가지

**절대 import** — 최상위 패키지부터 경로 전체를 명시한다.

```python
# config.py에서
from cf_module.config import CFConfig, DBConfig

# reader.py에서
from cf_module.config import DBConfig
```

**선택적 import (from … import …)** — 필요한 이름만 가져온다.

```python
# main.py:31-53
from cf_module.config import (
    VALID_TARGETS,
    BatchConfig,
    CFConfig,
    ContractParams,
    DBConfig,
    OutputConfig,
    ProjectionConfig,
    ScenarioConfig,
)
from cf_module.data.assumptions import AssumptionLoader, AssumptionSet
from cf_module.data.model_point import ModelPointSet, load_model_points
from cf_module.projection.projector import result_to_summary_df, run_projection
```

여러 이름을 괄호로 묶어 여러 줄에 나누면 가독성이 좋다.

**지연 import (함수 내부 import)** — 필요한 시점에만 로딩한다.

```python
# decrement.py:225
def _map_mortality_db(...):
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder, MortalityKeyBuilder
    ...
```

순환 참조 방지, 선택적 의존성 처리에 활용된다.

---

## 2. 데이터클래스 (@dataclass)

### 2-1. 기본 사용법

`@dataclass`는 `__init__`, `__repr__`, `__eq__` 등을 자동으로 생성하는 데코레이터다.

```python
# config.py:15-26
from dataclasses import dataclass, field

@dataclass
class DBConfig:
    """데이터베이스 접속 설정"""
    db_type: str = "sqlite"   # 기본값 있는 필드
    path: str = ""
    host: str = "localhost"
    port: int = 5432
    database: str = ""
    user: str = ""
    password: str = ""
    schema: str = "public"
```

기본값이 있는 필드는 반드시 기본값 없는 필드보다 뒤에 와야 한다.

---

### 2-2. field(default_factory=…) — 가변 기본값

리스트·딕셔너리·numpy 배열처럼 **가변(mutable) 객체**는 기본값으로 직접 쓸 수 없다.
모든 인스턴스가 같은 객체를 공유하게 되기 때문이다.

```python
# config.py:107
# 잘못된 예 (하지 말 것)
run_targets: list = ["ifrs17", "kics", "pricing"]   # 모든 인스턴스 공유!

# 올바른 예
run_targets: List[str] = field(default_factory=lambda: ["ifrs17", "kics", "pricing"])
```

```python
# assumptions.py:41-43
@dataclass
class MortalityTable:
    rates: Dict[str, np.ndarray] = field(default_factory=dict)
    revi_ym: np.ndarray = field(default_factory=lambda: np.array([]))
```

`default_factory`에는 **인수 없이 호출되는 callable**을 넘긴다.

---

### 2-3. field(default_factory=…)와 Optional 조합

```python
# model_point.py:105-106
@dataclass
class ModelPointSet:
    assm_div_vals: Optional[np.ndarray] = None   # (n_points, 15)
    rsk_rt_div_vals: Optional[np.ndarray] = None  # (n_points, 10)
```

`Optional[X]`는 `X | None`과 동일하다. 값이 없을 수 있는 필드에 사용한다.

---

### 2-4. 중첩 데이터클래스 — 설정 트리

```python
# config.py:93-110
@dataclass
class CFConfig:
    """CF Module 통합 설정"""
    db: DBConfig = field(default_factory=DBConfig)
    contract: ContractParams = field(default_factory=ContractParams)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    run_targets: List[str] = field(default_factory=lambda: ["ifrs17", "kics", "pricing"])
    debug: bool = False
```

중첩 구조로 관련 설정을 그룹화하면 접근이 명확해진다:

```python
config.db.path          # DB 경로
config.batch.n_workers  # 워커 수
config.projection.time_step  # 시간 단위
```

---

## 3. 타입 힌트 (Type Hints)

### 3-1. 기본 타입 힌트

```python
# main.py:63-64
def parse_args() -> argparse.Namespace:
    """커맨드라인 인자를 파싱한다."""
    ...

# main.py:144
def config_from_args(args: argparse.Namespace) -> CFConfig:
    ...
```

`->` 뒤에 반환 타입을, 인자 이름 뒤 `:`에 인자 타입을 적는다.

---

### 3-2. 컬렉션 타입

```python
from typing import Dict, List, Optional, Union

# reader.py:121-123
def _convert_named_params(
    self,
    sql: str,
    params: dict,           # 기본 dict
) -> tuple:                 # 기본 tuple
    ...

# model_point.py:161
def _normalize_numpy_keys(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    ...

# batch.py:29
def split_model_points(mp: ModelPointSet, chunk_size: int) -> List[ModelPointSet]:
    ...
```

파이썬 3.9+ 에서는 `dict[str, np.ndarray]`, `list[ModelPointSet]` 소문자 형태도 사용 가능하다.

---

### 3-3. Union과 파이프(|) 표기

```python
# reader.py:171-175  — 구버전 Union 표기
def execute_query(
    self,
    query: str,
    params: Union[dict, tuple] = (),   # dict 또는 tuple
) -> pd.DataFrame:
    ...

# batch.py:111  — 파이썬 3.10+ 파이프 표기
def run_batch_projection(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    config: CFConfig,
    progress_callback: Callable[[int, int], None] | None = None,
    pre_resolved: PreResolvedRates | None = None,
) -> pd.DataFrame:
    ...
```

`Union[X, None]`과 `Optional[X]`와 `X | None`은 모두 동일하다.

---

### 3-4. Callable 타입

```python
# batch.py:111
from typing import Callable

progress_callback: Callable[[int, int], None] | None = None
#                           ↑인자타입들    ↑반환타입
```

`Callable[[arg1_type, arg2_type], return_type]` 형식으로 함수 타입을 명시한다.

---

## 4. 프로퍼티 (@property)

### 4-1. 읽기 전용 계산 속성

`@property`는 메서드를 속성처럼 접근 가능하게 만든다.

```python
# config.py:60-63
@dataclass
class ProjectionConfig:
    max_proj_months: int = 1200

    @property
    def max_proj_years(self) -> int:
        return self.max_proj_months // 12
        # 정수 나눗셈: // 는 소수점 버림
```

```python
config = ProjectionConfig()
config.max_proj_months  # 1200  (필드 직접 접근)
config.max_proj_years   # 100   (프로퍼티 접근, 괄호 없음)
```

---

### 4-2. 복합 파라미터 조합 프로퍼티

```python
# config.py:39-51
@dataclass
class ContractParams:
    infrc_seq: int = 1
    idno_start: int = 0
    idno_end: int = 999_999_999
    assm_ym: str = "202306"

    @property
    def base_params(self) -> dict:
        """infrc_seq + IDNO 범위 기본 파라미터"""
        return {
            "infrc_seq": self.infrc_seq,
            "idno_start": self.idno_start,
            "idno_end": self.idno_end,
        }

    @property
    def assm_params(self) -> dict:
        """가정 쿼리용 파라미터 (base + assm_ym)"""
        return {**self.base_params, "assm_ym": self.assm_ym}
        #       ↑ dict 언팩킹으로 base_params에 assm_ym 추가
```

`**dict` 언팩킹으로 딕셔너리를 확장하는 패턴이다.

---

### 4-3. 위임 프로퍼티

```python
# config.py:113-114
@dataclass
class CFConfig:
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)

    @property
    def is_monthly(self) -> bool:
        return self.projection.time_step == "monthly"
```

중첩 설정의 값을 상위에서 편리하게 접근하는 위임 패턴이다.

---

## 5. 컨텍스트 매니저 (__enter__ / __exit__)

### 5-1. with 문과 컨텍스트 매니저

`with` 문은 자원의 획득과 해제를 보장한다.
`__enter__`와 `__exit__` 두 메서드를 구현하면 커스텀 컨텍스트 매니저가 된다.

```python
# reader.py:41-58
class DataReader:
    def __init__(self, db_config: DBConfig):
        self.db_config = db_config
        self._queries: dict = {}
        self._conn = None   # 커넥션은 초기에 None

    def __enter__(self):
        return self   # with 블록에서 as 뒤의 변수가 이 반환값

    def __exit__(self, *args):
        self.close()  # with 블록 종료 시 항상 실행

    def close(self) -> None:
        """캐싱된 커넥션을 종료한다."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
```

사용 예:

```python
# with 문을 쓰면 예외가 발생해도 close()가 보장된다
with DataReader(db_config) as reader:
    reader.load_queries("queries/")
    df = reader.fetch_data("II_INFRC", {"infrc_seq": 1})
# 여기서 자동으로 reader.close() 호출
```

---

### 5-2. 커넥션 캐싱 패턴

```python
# reader.py:62-66
def _get_conn_sqlite(self):
    """SQLite 커넥션을 반환한다 (캐싱)."""
    if self._conn is None:
        self._conn = sqlite3.connect(self.db_config.path)
    return self._conn
```

최초 호출 시만 커넥션을 생성하고, 이후에는 재사용하는 **지연 초기화(Lazy Initialization)** 패턴이다.

---

## 6. 딕셔너리 고급 패턴

### 6-1. dict 컴프리헨션

```python
# reader.py:245
# DataFrame의 각 컬럼을 numpy 배열로 변환
return {col: df[col].to_numpy() for col in df.columns}
#       ↑key  ↑value              ↑순회 대상
```

```python
# batch.py:152-157
futures = {
    executor.submit(
        _run_single_chunk,
        (chunk, assumptions, config, pre_chunks[idx]),
    ): idx
    for idx, chunk in enumerate(chunks)
}
```

`{값: 인덱스 for ...}` 형태로 Future 객체를 키로 하는 딕셔너리를 한 번에 만든다.

---

### 6-2. dict.get() — 안전한 접근

```python
# model_point.py:218-220
cls_cd  = data.get("cls_cd",  np.full(n, ""))   # 없으면 빈 배열 반환
cov_cd  = data.get("cov_cd",  np.full(n, ""))
clos_ym = data.get("clos_ym", np.full(n, ""))
```

`dict[key]`는 키 없으면 `KeyError`, `.get(key, default)`는 기본값을 반환한다.

---

### 6-3. ** 언팩킹으로 딕셔너리 합치기

```python
# config.py:51
return {**self.base_params, "assm_ym": self.assm_ym}

# projector.py:243-247 — 공통 컬럼 재사용
common = {
    "t": timing.t[0][mask],
    "duration_months": timing.duration_months[0][mask],
    "age": timing.age[0][mask],
}
specs = [
    ("01_timing.csv", {
        **common,                        # common 딕셔너리 먼저 펼치고
        "elapsed_months": timing.elapsed_months[0][mask],  # 추가 키 덮어쓰기
        "is_in_force": timing.is_in_force[0][mask],
    }),
    ...
]
```

나중에 오는 키가 앞의 키를 덮어쓴다.

---

### 6-4. set 연산으로 검증

```python
# config.py:118-122
def validate(self) -> None:
    invalid = set(self.run_targets) - VALID_TARGETS
    #         ↑집합 변환              ↑차집합 연산
    if invalid:
        raise ValueError(f"잘못된 run_targets: {invalid}.")

# model_point.py:186-188
def _validate_numpy(data: Dict[str, np.ndarray]) -> None:
    missing = MP_REQUIRED_COLUMNS - set(data.keys())
    if missing:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing}")
```

`set A - set B` = A에는 있고 B에는 없는 원소들. 누락/초과 검증에 매우 유용하다.

---

## 7. 리스트 컴프리헨션과 제너레이터

### 7-1. 리스트 컴프리헨션 — 기본

```python
# model_point.py:38-39
ASSM_DIV_VAL_COLS = [f"ASSM_DIV_VAL{i}" for i in range(1, 16)]
# → ["ASSM_DIV_VAL1", "ASSM_DIV_VAL2", ..., "ASSM_DIV_VAL15"]

RSK_RT_DIV_VAL_COLS = [f"RSK_RT_DIV_VAL{i}" for i in range(1, 11)]
```

---

### 7-2. 조건부 리스트 컴프리헨션

```python
# model_point.py:289
present = [c for c in col_names if c in data]
#                                  ↑조건 필터

# model_point.py:111
extra_cols = [c for c in self.df.columns if c not in MP_REQUIRED_COLUMNS]
```

---

### 7-3. enumerate — 인덱스와 값 동시 순회

```python
# model_point.py:295-297
for idx, col in enumerate(col_names):
    if col in data:
        result[:, idx] = _to_str_array(data[col])
```

`enumerate(iterable)` → `(0, item0), (1, item1), ...` 형태로 인덱스를 함께 제공한다.

---

### 7-4. min()의 key 인자 — 커스텀 비교

```python
# ifrs17.py:167
closest = min(factors.keys(), key=lambda k: abs(k - confidence_level))
#              ↑비교 대상     ↑각 원소를 이 함수의 결과값으로 비교
```

`key` 인자에 함수를 넘기면 각 원소를 그 함수 결과로 비교한다. `lambda`는 이름 없는 익명 함수다.

---

## 8. 함수 설계 패턴

### 8-1. 기본값 인자와 키워드 전용 인자

```python
# ifrs17.py:37-42
def calc_ifrs17(
    result: ProjectionResult,
    ra_confidence_level: float = 0.75,   # 기본값
    ra_method: str = "cost_of_capital",  # 기본값
    coc_rate: float = 0.06,              # 기본값
) -> IFRS17Result:
    ...
```

기본값이 있는 인자는 호출 시 생략 가능하다:

```python
calc_ifrs17(result)                          # 기본값 전부 사용
calc_ifrs17(result, coc_rate=0.08)           # coc_rate만 재정의
calc_ifrs17(result, ra_method="quantile")    # ra_method만 재정의
```

---

### 8-2. 클로저 — 함수 내부 함수

```python
# reader.py:144-151
def _convert_named_params(self, sql, params):
    seen = {}
    param_list = []

    def replacer(match):          # 내부 함수 정의
        name = match.group(1)
        if name not in params:
            return match.group(0)
        if name not in seen:
            param_list.append(params[name])   # 외부 변수 참조
            seen[name] = len(param_list)      # 외부 변수 수정
        return f"${seen[name]}"

    converted_sql = _NAMED_PARAM_RE.sub(replacer, sql)
    return converted_sql, param_list
```

내부 함수(`replacer`)가 외부 함수의 변수(`seen`, `param_list`, `params`)를 참조하는 것을 **클로저**라고 한다.

---

### 8-3. *args — 가변 위치 인자

```python
# reader.py:51
def __exit__(self, *args):
    self.close()
```

`*args`는 위치 인자를 튜플로 받는다. 개수를 신경 쓰지 않을 때 사용한다.

```python
# io/writer.py — 가변 키워드 인자 예시
def read_csv(self, file_path: str, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(file_path, **kwargs)
    #                              ↑받은 키워드를 그대로 전달
```

`**kwargs`는 키워드 인자를 딕셔너리로 받아, `**kwargs`로 다시 전달하는 **패스스루(pass-through)** 패턴이다.

---

### 8-4. 가드 절 (Guard Clause) 패턴

```python
# timing.py:174-177
def to_yearly(timing: TimingResult) -> TimingResult:
    if timing.n_steps == 0:   # 빈 경우 즉시 반환 (guard clause)
        return timing
    # 이후 로직은 n_steps > 0이 보장됨
    yearly_indices = np.arange(...)
    ...
```

깊은 중첩 대신, 불가능한 경우를 먼저 처리하고 조기 반환하는 패턴이다.

---

### 8-5. getattr() — 안전한 속성 접근

```python
# main.py:172
debug=getattr(args, "debug", False)
# args.debug 속성이 없으면 False 반환
```

`getattr(obj, name, default)` — 속성이 없어도 예외 없이 기본값을 반환한다.

---

## 9. numpy 벡터화 핵심 패턴

### 9-1. 브로드캐스팅 — shape 자동 확장

shape이 맞지 않는 배열끼리 연산할 때 자동으로 크기를 맞춘다.

```python
# timing.py:122-127
t_1d = np.arange(max_steps, dtype=np.int32)     # shape: (max_steps,)
t    = np.broadcast_to(t_1d[np.newaxis, :], (n, max_steps)).copy()
#                              ↑ (1, max_steps) → (n, max_steps)

elapsed_col = elapsed_month_0[:, np.newaxis]     # shape: (n, 1)
duration_months = elapsed_col + t               # (n, 1) + (n, max_steps) → (n, max_steps)
```

`np.newaxis`는 새 축을 삽입해 shape을 조정한다:
- `arr[np.newaxis, :]` → 1행 추가 → (1, n)
- `arr[:, np.newaxis]` → 1열 추가 → (n, 1)

---

### 9-2. np.where — 조건부 선택

```python
# timing.py:146-149
t                = np.where(is_in_force, t, 0)
duration_months  = np.where(is_in_force, duration_months, 0)
duration_years   = np.where(is_in_force, duration_years, 0)
age              = np.where(is_in_force, age, 0)
# is_in_force가 True인 위치는 원본값, False인 위치는 0
```

```python
# decrement.py:602-603
wx = np.where(pay_mask,  pre_resolved.lapse_pay[row_idx, pay_idx],   wx)
wx = np.where(npay_mask, pre_resolved.lapse_npay[row_idx, npay_idx], wx)
```

`np.where(condition, true_values, false_values)` — Python의 삼항 연산자(`a if c else b`)와 동일하지만 배열 전체에 적용된다.

---

### 9-3. np.clip — 범위 제한

```python
# decrement.py:164
dx_monthly = np.clip(dx_monthly, 0.0, 1.0)   # [0, 1] 범위로 강제

# decrement.py:409
pay_idx = np.clip(dur_safe - 1, 0, len(lapse_rate_1) - 1)
# 음수 인덱스와 범위 초과 인덱스를 동시에 방지
```

`np.clip(arr, a_min, a_max)` — 각 원소를 `[a_min, a_max]` 범위로 자른다.

---

### 9-4. np.cumprod — 누적 곱

```python
# decrement.py:170-171
tpx = np.ones((n, s), dtype=np.float64)
if s > 1:
    tpx[:, 1:] = np.cumprod(survive_monthly[:, :-1], axis=1)
    # axis=1: 열 방향(시간축)으로 누적 곱
    # survive_monthly[:, :-1]: 마지막 열 제외 (t=0 ~ t=s-2)
    # tpx[:, 1:]: 두 번째 열부터 채움 (t=1 ~ t=s-1)
```

`t` 시점의 생존확률 = `(1-dx₀) × (1-dx₁) × ... × (1-dx_{t-1})`를 한 줄로 표현한다.

---

### 9-5. 팬시 인덱싱 (Fancy Indexing)

```python
# decrement.py:599-603
row_idx = np.arange(n)[:, np.newaxis]   # shape: (n, 1)

# 각 행(MP)마다 다른 열 인덱스로 접근
wx = np.where(pay_mask,
              pre_resolved.lapse_pay[row_idx, pay_idx],    # (n, s)
              wx)
```

`arr[row_indices, col_indices]` — 행·열 인덱스 배열로 각 위치의 값을 한번에 추출한다.

---

### 9-6. np.tile / np.broadcast_to — 배열 복제

```python
# decrement.py:127
qx_annual = np.tile(np.sum(qx_be_annual_by_risk, axis=1), (n, 1))
# axis=1 합산: (n_steps,) → tile로 (n_points, n_steps)로 확장
```

`np.tile(arr, (rows, cols))` — arr을 rows × cols 방향으로 반복 복제한다.

---

### 9-7. dtype 지정 — 메모리와 성능

```python
# timing.py:90, 97-98
elapsed_month_0 = (...).astype(np.int32)    # 32비트 정수 (메모리 절약)
bterm_months    = (mp.bterm * 12).astype(np.int32)

# timing.py:169
tpx = np.ones((n, s), dtype=np.float64)    # 64비트 실수 (정밀도 확보)
```

| dtype | 바이트 | 범위 / 정밀도 | 용도 |
|-------|--------|-------------|------|
| `np.int32` | 4 | ±21억 | 개월수, 나이, 기간 |
| `np.int64` | 8 | ±9.2경 | 큰 정수 연산 |
| `np.float64` | 8 | 15자리 정밀도 | 금액, 확률 |

---

## 10. 예외 처리

### 10-1. raise — 예외 발생

```python
# model_point.py:185-188
def _validate_numpy(data: Dict[str, np.ndarray]) -> None:
    missing = MP_REQUIRED_COLUMNS - set(data.keys())
    if missing:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing}")

    n = len(next(iter(data.values()))) if data else 0
    if n == 0:
        raise ValueError("Model Point가 비어 있습니다.")
```

```python
# reader.py:185-186
else:
    raise ValueError(f"지원하지 않는 DB 타입: {db_type}")
```

예외 종류 선택 기준:
- `ValueError` — 인자의 **값**이 잘못된 경우
- `KeyError` — 딕셔너리 키 없는 경우
- `FileNotFoundError` — 파일 없는 경우
- `ImportError` — 모듈 없는 경우
- `NotImplementedError` — 미구현 기능 호출 시

---

### 10-2. try / except — 예외 처리

```python
# batch.py:162-167
try:
    df = future.result()
    results.append(df)
except Exception as e:
    logger.error(f"청크 {idx} 프로젝션 실패: {e}")
    raise    # 상위로 재전파 (처리 후 다시 던지기)
```

```python
# reader.py:73-76
try:
    import duckdb
except ImportError:
    raise ImportError("DuckDB를 사용하려면 `pip install duckdb`를 실행하세요.")
```

---

## 11. 병렬 처리 (concurrent.futures)

### 11-1. ProcessPoolExecutor — 멀티프로세스

```python
# batch.py:151-172
from concurrent.futures import ProcessPoolExecutor, as_completed

with ProcessPoolExecutor(max_workers=batch_cfg.n_workers) as executor:
    # 작업 제출: {future: 인덱스} 딕셔너리 컴프리헨션
    futures = {
        executor.submit(
            _run_single_chunk,              # 실행할 함수
            (chunk, assumptions, config, pre_chunks[idx]),  # 인자 (튜플)
        ): idx
        for idx, chunk in enumerate(chunks)
    }

    # 완료된 순서대로 결과 수집
    for future in as_completed(futures):
        idx = futures[future]               # 어느 청크인지 확인
        try:
            df = future.result()            # 결과 추출 (예외도 여기서 발생)
            results.append(df)
        except Exception as e:
            logger.error(f"청크 {idx} 프로젝션 실패: {e}")
            raise
```

`ProcessPoolExecutor` vs `ThreadPoolExecutor`:
- `ProcessPoolExecutor` — 별도 프로세스 → GIL 우회 → CPU 집약적 작업에 적합 (계리 계산 등)
- `ThreadPoolExecutor` — 별도 스레드 → GIL 공유 → I/O 대기 작업에 적합 (파일 읽기 등)

---

### 11-2. 직렬화 가능 함수 필요

```python
# batch.py:91-104
def _run_single_chunk(args: tuple) -> pd.DataFrame:
    """단일 청크 프로젝션 실행 (ProcessPoolExecutor용 직렬화 가능 함수)"""
    chunk_mp, assumptions, config, pre_resolved_chunk = args
    result = run_projection(chunk_mp, assumptions, config, ...)
    return result_to_summary_df(result)
```

`ProcessPoolExecutor`에 넘기는 함수는 **pickle** 직렬화가 가능해야 한다.
- 모듈 최상위에 정의된 함수 → 가능
- 람다 함수, 중첩 함수 → 불가능

---

### 11-3. math.ceil — 올림 나눗셈

```python
# batch.py:43
import math
n_chunks = math.ceil(n / chunk_size)
# 예: n=25000, chunk_size=10000 → ceil(2.5) = 3
```

`//` (내림 정수 나눗셈)과 `math.ceil()` (올림)의 차이:

```python
25000 // 10000      # 2  (내림 → 마지막 청크 누락!)
math.ceil(25000 / 10000)  # 3  (올림 → 모든 데이터 처리)
```

---

## 12. CLI 인자 파싱 (argparse)

```python
# main.py:63-141
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cf_module",
        description="CF Module - 보험 Cash Flow 프로젝션 엔진",
    )

    # 문자열 인자
    parser.add_argument("--db-path", default=None, help="DB 파일 경로")

    # 정수 인자
    parser.add_argument("--chunk-size", type=int, default=10_000)

    # 선택지 제한
    parser.add_argument(
        "--db-type",
        choices=["sqlite", "duckdb"],
        default="sqlite",
    )

    # 복수 선택 (nargs="+": 1개 이상)
    parser.add_argument(
        "--target",
        nargs="+",
        choices=sorted(VALID_TARGETS),
    )

    # 옵션 인자 (nargs="?": 0개 또는 1개)
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        const=100,    # --sample만 쓰고 값 없을 때 사용
        nargs="?",
    )

    # 플래그 (--debug 있으면 True)
    parser.add_argument("--debug", action="store_true")

    return parser.parse_args()
```

| 옵션 | 의미 |
|------|------|
| `type=int` | 문자열 → int 자동 변환 |
| `default=X` | 인자 없을 때 기본값 |
| `choices=[...]` | 허용값 제한 |
| `nargs="+"` | 1개 이상 값 받기 |
| `nargs="?"` | 0개 또는 1개 |
| `const=X` | `nargs="?"` 에서 값 없을 때 |
| `action="store_true"` | 플래그 (True/False) |

---

## 13. 로깅 패턴

### 13-1. 모듈별 로거 생성

```python
# utils/logger.py:11-26
import logging
import sys

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(f"cf_module.{name}")

    if not logger.handlers:               # 중복 핸들러 방지
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)

    logger.setLevel(level)
    return logger
```

각 모듈에서 사용:

```python
# projector.py:30
logger = get_logger("projector")  # 모듈 수준 변수

def run_projection(...):
    logger.info(f"프로젝션 시작: {mp.n_points}건")
    logger.info(f"시간축 생성 완료: {timing.n_steps}시점")
    logger.error(f"오류 발생: {e}")
```

로그 레벨 순서: `DEBUG` < `INFO` < `WARNING` < `ERROR` < `CRITICAL`

---

## 14. 파일 경로 (pathlib)

### 14-1. Path 객체 기본 사용

```python
# reader.py:94-110
from pathlib import Path

def load_queries(self, queries_path: str) -> dict:
    path = Path(queries_path)           # 문자열 → Path 객체

    if path.is_dir():                   # 디렉터리 여부 확인
        return self._load_queries_from_dir(path)
    elif path.is_file() and path.suffix == ".json":  # 파일 여부, 확장자
        return self._load_queries_from_json(path)
    else:
        raise FileNotFoundError(f"쿼리 경로를 찾을 수 없습니다: {queries_path}")

def _load_queries_from_dir(self, dir_path: Path) -> dict:
    self._queries = {}
    for sql_file in sorted(dir_path.glob("*.sql")):   # 패턴 매칭
        query_name = sql_file.stem                     # 확장자 제외 파일명
        sql = sql_file.read_text(encoding="utf-8").strip()
        self._queries[query_name] = {"query": sql}
    return self._queries
```

| 속성/메서드 | 설명 | 예시 |
|-------------|------|------|
| `path.stem` | 확장자 없는 파일명 | `"reader"` |
| `path.suffix` | 확장자 | `".py"` |
| `path.name` | 파일명 전체 | `"reader.py"` |
| `path.parent` | 상위 디렉터리 | `Path("cf_module/io")` |
| `path.is_dir()` | 디렉터리 여부 | `True/False` |
| `path.is_file()` | 파일 여부 | `True/False` |
| `path.glob("*.sql")` | 패턴 매칭 | 이터레이터 |
| `path.read_text()` | 텍스트 읽기 | 문자열 |

---

### 14-2. os.path vs pathlib

```python
# projector.py:237 — os.path 스타일 (구버전)
import os
debug_dir = os.path.join(output_dir, "debug")
os.makedirs(debug_dir, exist_ok=True)

# pathlib 스타일 (현대적)
from pathlib import Path
debug_dir = Path(output_dir) / "debug"   # / 연산자로 경로 결합
debug_dir.mkdir(parents=True, exist_ok=True)
```

`pathlib`이 더 직관적이나, 두 스타일 모두 사용된다.

---

## 15. 정규표현식 (re)

### 15-1. 모듈 수준 컴파일

```python
# reader.py:26
import re

# 모듈 로딩 시 한 번만 컴파일 → 반복 사용 시 성능 유리
_NAMED_PARAM_RE = re.compile(r":([A-Za-z_]\w*)")
#                              ↑ named group 없는 단순 그룹
```

패턴 분석: `:([A-Za-z_]\w*)`
- `:` — 콜론 리터럴
- `(...)` — 캡처 그룹
- `[A-Za-z_]` — 첫 글자: 영문자 또는 밑줄
- `\w*` — 이후: 영문자, 숫자, 밑줄 0개 이상

---

### 15-2. re.sub with 함수

```python
# reader.py:153
converted_sql = _NAMED_PARAM_RE.sub(replacer, sql)
# ":infrc_seq" → "$1"
# ":idno_start" → "$2"
```

`pattern.sub(repl, string)` — `repl`이 함수이면 각 매치마다 호출하고 반환값으로 치환한다.

---

## 16. 데이터 흐름 전체 조감도

```
main.py              main.py
parse_args()    →    config_from_args()   →   CFConfig 생성
                                                   │
                                      ┌────────────┘
                                      ▼
                         reader.py: DataReader
                              │  load_queries()
                              │  fetch_numpy()  ──────────────────────────┐
                              │                                            │
                    ┌─────────┴─────────┐                                 │
                    ▼                   ▼                                  ▼
            model_point.py       assumptions.py                    numpy dict
            load_model_points()  AssumptionLoader.load_all()
                    │                   │
                    ▼                   ▼
             ModelPointSet        AssumptionSet
                    │                   │
                    └─────────┬─────────┘
                              ▼
                      projector.py: run_projection()
                         1. build_timing()       → TimingResult     (n, s)
                         2. build_decrement()    → DecrementResult  (n, s)
                         3. calc_premium_cf()    → PremiumCF        (n, s)
                         4. calc_benefit_cf()    → BenefitCF        (n, s)
                         5. calc_expense_cf()    → ExpenseCF        (n, s)
                         6. calc_reserve()       → ReserveResult    (n, s)
                         7. build_discount()     → DiscountResult   (n, s)
                         8. calc_present_value() → pv_* (n,)
                              │
                              ▼
                       ProjectionResult
                         │        │        │
                   ifrs17.py  kics.py  pricing.py
                   calc_ifrs17()  calc_kics()  calc_pricing()
                         │        │        │
                         └────────┴────────┘
                                  ▼
                           writer.py: DataWriter.write()
                           CSV / Excel 출력
```

각 단계는 `@dataclass`로 정의된 결과 객체를 다음 단계로 전달한다.
모든 중간 배열은 `shape (n_points, n_steps)` 2D numpy 배열이다.

---

## 핵심 문법 패턴 요약

| 패턴 | 파일:줄 | 핵심 포인트 |
|------|---------|------------|
| `@dataclass` | `config.py:15` | `__init__` 자동 생성 |
| `field(default_factory=)` | `config.py:95` | 가변 기본값 처리 |
| `@property` | `config.py:39` | 계산된 읽기 전용 속성 |
| `__enter__/__exit__` | `reader.py:48` | with 문 자원 관리 |
| `Optional[X]` | `model_point.py:105` | None 허용 타입 힌트 |
| `Union[X, Y]` / `X \| Y` | `reader.py:174` | 복수 타입 힌트 |
| `{k: v for ...}` | `reader.py:245` | dict 컴프리헨션 |
| `{**a, **b}` | `config.py:51` | dict 언팩 병합 |
| `set A - set B` | `config.py:118` | 차집합 검증 |
| `np.where(cond, a, b)` | `timing.py:146` | 조건부 배열 선택 |
| `np.newaxis` | `timing.py:126` | 브로드캐스팅 축 추가 |
| `np.clip(arr, lo, hi)` | `decrement.py:164` | 범위 제한 |
| `np.cumprod` | `decrement.py:171` | 누적 곱 (생존확률) |
| `arr[row_idx, col_idx]` | `decrement.py:602` | 팬시 인덱싱 |
| `ProcessPoolExecutor` | `batch.py:151` | 멀티프로세스 병렬 처리 |
| `as_completed()` | `batch.py:160` | 완료 순서로 결과 수집 |
| `math.ceil()` | `batch.py:43` | 올림 나눗셈 |
| `Path.glob()` | `reader.py:106` | 파일 패턴 검색 |
| `re.compile()` | `reader.py:26` | 정규식 사전 컴파일 |
| `pattern.sub(fn, str)` | `reader.py:153` | 함수 기반 문자 치환 |
| `enumerate()` | `model_point.py:295` | 인덱스+값 동시 순회 |
| `min(iter, key=fn)` | `ifrs17.py:167` | 커스텀 최솟값 |
| `getattr(obj, name, default)` | `main.py:172` | 안전한 속성 접근 |
| `lambda` | `config.py:107` | 익명 함수 |

---

*이 문서는 `cf_module` 소스코드를 기반으로 실제 사용 예시와 함께 파이썬 문법을 설명한다.*
*각 섹션의 파일:줄 정보로 원본 코드를 직접 확인할 수 있다.*
