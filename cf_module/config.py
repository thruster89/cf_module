"""
전역 설정 모듈

DB 경로, 결산년월, 시나리오, 시간축 단위 등 프로젝션에 필요한 모든 설정을 관리한다.
"""

from dataclasses import dataclass, field
from typing import List, Optional

# 지원하는 런셋(산출 목적) 목록
VALID_TARGETS = {"ifrs17", "kics", "pricing"}


@dataclass
class DBConfig:
    """데이터베이스 접속 설정"""
    db_type: str = "sqlite"  # "sqlite", "duckdb", "csv"
    path: str = ""
    # PostgreSQL/Oracle 접속 정보 (해당 시)
    host: str = "localhost"
    port: int = 5432
    database: str = ""
    user: str = ""
    password: str = ""
    schema: str = "public"


@dataclass
class ContractParams:
    """계약 기본 파라미터 (기존 conn.py 역할)"""
    exe_setup_id: tuple = ("sample1",)
    clos_ym: str = "202309"          # 결산년월 (yyyymm)
    assm_ym: str = "202306"          # 가정년월
    assm_grp_id: tuple = ("AGR06328",)
    infrc_seq: int = 1               # conn.py의 II_INFRC (계약 구분자)
    idno_start: int = 0              # INFRC_IDNO 범위 시작 (배치 로딩)
    idno_end: int = 999_999_999      # INFRC_IDNO 범위 끝 (배치 로딩)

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


@dataclass
class ProjectionConfig:
    """프로젝션 설정"""
    time_step: str = "monthly"       # "monthly" | "yearly"
    max_proj_months: int = 1200      # 최대 프로젝션 개월수 (100년)
    base_date: str = "202309"        # 기준일 (yyyymm)

    @property
    def max_proj_years(self) -> int:
        return self.max_proj_months // 12


@dataclass
class BatchConfig:
    """배치 처리 설정"""
    chunk_size: int = 10_000         # MP 청크 크기
    n_workers: int = 4               # 병렬 워커 수
    use_multiprocessing: bool = True


@dataclass
class ScenarioConfig:
    """시나리오 설정 (금리 충격 등)"""
    scenario_id: str = "BASE"
    interest_rate_shock: float = 0.0  # 금리 충격 (bp)
    mortality_multiplier: float = 1.0  # 위험률 배수
    lapse_multiplier: float = 1.0      # 해약률 배수


@dataclass
class OutputConfig:
    """출력 설정"""
    output_dir: str = "./output"
    output_format: str = "csv"       # "csv", "excel", "db"
    # DB 출력 시 설정
    output_db: Optional[DBConfig] = None


@dataclass
class CFConfig:
    """CF Module 통합 설정"""
    db: DBConfig = field(default_factory=DBConfig)
    contract: ContractParams = field(default_factory=ContractParams)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # 쿼리 정의 경로 (디렉터리 또는 JSON 파일)
    queries_path: str = "queries"

    # 실행 대상 런셋 (기본: 전부)
    # "ifrs17", "kics", "pricing" 중 선택
    run_targets: List[str] = field(default_factory=lambda: ["ifrs17", "kics", "pricing"])

    # 가정 로딩 스킵 여부 (pricing 단독 모드 시 validate()에서 자동 설정)
    skip_assumptions: bool = False

    # 디버그 모드: 단건 MP 중간테이블 CSV 출력
    debug: bool = False

    @property
    def is_monthly(self) -> bool:
        return self.projection.time_step == "monthly"

    @property
    def is_pricing_only(self) -> bool:
        """pricing 단독 실행 모드 여부"""
        return set(self.run_targets) == {"pricing"}

    def validate(self) -> None:
        """설정값 유효성 검증 및 모드별 자동 보정"""
        invalid = set(self.run_targets) - VALID_TARGETS
        if invalid:
            raise ValueError(
                f"잘못된 run_targets: {invalid}. "
                f"허용값: {VALID_TARGETS}"
            )

        # pricing 단독 모드 자동 보정
        if self.is_pricing_only:
            # time_step 미명시(monthly 기본값) 시 yearly로 전환
            if self.projection.time_step == "monthly":
                self.projection.time_step = "yearly"
            # 가정 로딩 스킵 활성화
            self.skip_assumptions = True
