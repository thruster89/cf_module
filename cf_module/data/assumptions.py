"""
가정(Assumption) 로딩 모듈

위험률(qx), 해약률(wx), 사업비율, 금리 등 보험 계리 가정 데이터를 로딩한다.
기존 코드의 복합키(^, |) 기반 조회 로직을 범용화한다.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from cf_module.config import CFConfig
from cf_module.io.reader import DataReader
from cf_module.utils.logger import get_logger

logger = get_logger("assumptions")


@dataclass
class MortalityTable:
    """위험률 테이블

    Attributes:
        rsk_rt_cd: 위험률 코드 배열
        rsk_rt_nm: 위험률 명칭 배열
        chr_cd: 특성코드 배열 ('A'=연령별, 'S'=고정)
        mm_trf_way_cd: 월변환방식 (1=연리→월리, 2=월리/12)
        div_keys: 분류키 배열 (n_risks, 10)
        rates: 위험률 값 dict {composite_key: rate_array}
        revi_ym: 적용 리비전 년월 배열
        raw_chr: IR_RSKRT_CHR 원시 DataFrame
        raw_val: IR_RSKRT_VAL 원시 numpy 배열
    """
    rsk_rt_cd: np.ndarray
    rsk_rt_nm: np.ndarray
    chr_cd: np.ndarray
    mm_trf_way_cd: np.ndarray
    div_keys: np.ndarray
    rates: Dict[str, np.ndarray] = field(default_factory=dict)
    revi_ym: np.ndarray = field(default_factory=lambda: np.array([]))
    raw_chr: Optional[pd.DataFrame] = None
    raw_val: Optional[np.ndarray] = None


@dataclass
class LapseTable:
    """해약률 테이블

    Attributes:
        rates_pay: 납입기간 해약률 dict {composite_key: rate_array}
        rates_npay: 납입후 해약률 dict {composite_key: rate_array}
        driver_config: 가정 드라이버 설정
        raw_data: IA_T_TRMNAT_RT 원시 numpy 배열
        raw_keys: 복합키 배열
    """
    rates_pay: Dict[str, np.ndarray] = field(default_factory=dict)
    rates_npay: Dict[str, np.ndarray] = field(default_factory=dict)
    driver_config: np.ndarray = field(default_factory=lambda: np.array([]))
    raw_data: Optional[np.ndarray] = None
    raw_keys: Optional[np.ndarray] = None


@dataclass
class ExpenseTable:
    """사업비율 테이블

    Attributes:
        acq_rate: 신계약비율 dict {key: rate}
        maint_rate: 유지비율 dict {key: rate}
        collect_rate: 수금비율 dict {key: rate}
    """
    acq_rate: Dict[str, float] = field(default_factory=dict)
    maint_rate: Dict[str, float] = field(default_factory=dict)
    collect_rate: Dict[str, float] = field(default_factory=dict)


@dataclass
class InterestRate:
    """금리 커브

    Attributes:
        term_months: 기간(월) 배열
        spot_rates: 현물금리 배열
        forward_rates: 선도금리 배열
    """
    term_months: np.ndarray = field(default_factory=lambda: np.array([]))
    spot_rates: np.ndarray = field(default_factory=lambda: np.array([]))
    forward_rates: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class SkewTable:
    """왜도(Skew) 테이블

    Attributes:
        rates: 왜도 값 dict {composite_key: skew_array}
        raw_data: IA_T_SKEW 원시 numpy 배열
        raw_keys: 복합키 배열
    """
    rates: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_data: Optional[np.ndarray] = None
    raw_keys: Optional[np.ndarray] = None


@dataclass
class ReserveTable:
    """DB에서 로딩한 준비금(V) 테이블

    Attributes:
        v_end: 연도별 기말 준비금 (n_points, max_years)
        max_years: 최대 연도수
    """
    v_end: np.ndarray  # (n_points, max_years)
    max_years: int = 120


@dataclass
class AssumptionSet:
    """전체 가정 데이터셋"""
    mortality: MortalityTable
    lapse: LapseTable
    expense: ExpenseTable
    interest: InterestRate
    skew: SkewTable
    reserve: ReserveTable = field(default_factory=lambda: ReserveTable(v_end=np.zeros((0, 120))))
    # 경과년도별 지급률: {composite_key: rate_array}
    beprd_defry_rt: Dict[str, np.ndarray] = field(default_factory=dict)
    # BEPRD 원시 데이터 (키 매칭용)
    beprd_raw_data: Optional[np.ndarray] = None
    beprd_raw_keys: Optional[np.ndarray] = None


class AssumptionLoader:
    """가정 데이터 로더

    기존 코드의 복합키 기반 가정 조회 로직을 통합 관리한다.
    """

    def __init__(self, reader: DataReader, config: CFConfig):
        self.reader = reader
        self.config = config

    def load_all(
        self,
        params: Optional[tuple] = None,
        mp_ids: Optional[np.ndarray] = None,
        mp: Optional[Any] = None,
    ) -> AssumptionSet:
        """전체 가정 데이터를 로딩한다.

        Args:
            params: 쿼리 파라미터
            mp_ids: MP ID 배열 (준비금 정렬용)
            mp: ModelPointSet (DB 모드에서 가정 키 구축에 사용)
        """
        logger.info("가정 데이터 로딩 시작")

        mortality = self._load_mortality(params)
        lapse = self._load_lapse(params)
        expense = self._load_expense(params)
        interest = self._load_interest(params)
        skew = self._load_skew(params)
        reserve = self._load_reserve(params, mp_ids)
        beprd_rates, beprd_raw_data, beprd_raw_keys = self._load_beprd_defry_rt(params)

        logger.info("가정 데이터 로딩 완료")
        return AssumptionSet(
            mortality=mortality,
            lapse=lapse,
            expense=expense,
            interest=interest,
            skew=skew,
            reserve=reserve,
            beprd_defry_rt=beprd_rates,
            beprd_raw_data=beprd_raw_data,
            beprd_raw_keys=beprd_raw_keys,
        )

    def _load_mortality(self, params: Optional[tuple]) -> MortalityTable:
        """위험률 데이터를 로딩한다.

        IP_R_RSKRT_C (상품별 위험률 코드) → IR_RSKRT_CHR (위험률 특성)
        → IR_RSKRT_VAL (위험률 값)

        Note: IR_RSKRT_CHR은 4-파라미터(parametersd), IR_RSKRT_VAL은 2-파라미터(parameters)
        """
        logger.info("위험률 로딩")

        # IR_RSKRT_CHR: 4-파라미터 (UNION ALL 쿼리)
        try:
            df_chr = self.reader.fetch_data("IR_RSKRT_CHR", params or ())
        except (KeyError, Exception):
            logger.warning("IR_RSKRT_CHR 쿼리 실패, 빈 위험률 테이블 반환")
            return MortalityTable(
                rsk_rt_cd=np.array([]),
                rsk_rt_nm=np.array([]),
                chr_cd=np.array([]),
                mm_trf_way_cd=np.array([]),
                div_keys=np.array([]),
            )

        # IR_RSKRT_VAL: 2-파라미터 (params의 앞쪽 2개만 사용)
        val_params = params[:2] if params and len(params) >= 2 else params
        try:
            df_val = self.reader.fetch_data("IR_RSKRT_VAL", val_params or ())
        except (KeyError, Exception):
            df_val = pd.DataFrame()

        # 위험률 특성 정보 추출
        rsk_rt_cd = df_chr["RSK_RT_CD"].to_numpy() if "RSK_RT_CD" in df_chr.columns else np.array([])
        rsk_rt_nm = df_chr["RSK_RT_NM"].to_numpy() if "RSK_RT_NM" in df_chr.columns else np.array([])
        chr_cd = df_chr["RSK_RT_CHR_CD"].to_numpy() if "RSK_RT_CHR_CD" in df_chr.columns else np.array([])
        mm_trf = df_chr["MM_TRF_WAY_CD"].to_numpy() if "MM_TRF_WAY_CD" in df_chr.columns else np.array([])
        revi_ym = df_chr["REVI_YM"].to_numpy() if "REVI_YM" in df_chr.columns else np.array([])

        # 분류키 (DIV_VAL 컬럼들)
        div_cols = [c for c in df_chr.columns if "DIV" in c.upper() and "VAL" in c.upper()]
        div_keys = df_chr[div_cols].to_numpy() if div_cols else np.array([])

        # 위험률 값을 복합키 dict로 변환
        rates = self._build_mortality_rates(df_chr, df_val)

        # 원시 데이터 보존
        raw_val = df_val.to_numpy() if not df_val.empty else None

        return MortalityTable(
            rsk_rt_cd=rsk_rt_cd,
            rsk_rt_nm=rsk_rt_nm,
            chr_cd=chr_cd,
            mm_trf_way_cd=mm_trf,
            div_keys=div_keys,
            rates=rates,
            revi_ym=revi_ym,
            raw_chr=df_chr,
            raw_val=raw_val,
        )

    def _build_mortality_rates(
        self, df_chr: pd.DataFrame, df_val: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """위험률 값을 복합키 기반 dict로 구축한다.

        복합키 형식: RSK_RT_CD^REVI_YM^DIV_VAL1^...^DIV_VAL10[^AGE]
        """
        if df_val.empty:
            return {}

        rates: Dict[str, np.ndarray] = {}

        # 키 컬럼 식별
        key_cols = ["RSK_RT_CD", "REVI_YM"]
        div_val_cols = [c for c in df_val.columns if c.startswith("RSK_RT_DIV_VAL")]
        div_val_cols.sort()
        key_cols.extend(div_val_cols)

        has_age = "AGE" in df_val.columns
        has_pass_y = "PASS_YYCNT" in df_val.columns
        rate_col = "RSK_RT" if "RSK_RT" in df_val.columns else None

        if rate_col is None:
            return rates

        # 복합키 생성 및 rates dict 구축
        val_arr = df_val[key_cols].fillna("").astype(str).to_numpy()
        composite_keys = np.array(["^".join(row) for row in val_arr])

        if has_age:
            ages = df_val["AGE"].fillna("").astype(str).to_numpy()
            composite_keys = np.char.add(composite_keys, "^")
            composite_keys = np.char.add(composite_keys, ages)

        rate_values = df_val[rate_col].to_numpy(dtype=np.float64)

        for key, rate in zip(composite_keys, rate_values):
            rates[key] = rate

        return rates

    def _load_lapse(self, params: Optional[tuple]) -> LapseTable:
        """해약률 데이터를 로딩한다."""
        logger.info("해약률 로딩")

        try:
            df_trmnat = self.reader.fetch_data("IA_T_TRMNAT_RT", ())
        except (KeyError, Exception):
            logger.warning("IA_T_TRMNAT_RT 쿼리 실패, 빈 해약률 테이블 반환")
            return LapseTable()

        try:
            df_driver = self.reader.fetch_data("IA_M_ASSM_DRIV", ())
        except (KeyError, Exception):
            df_driver = pd.DataFrame()

        rates_pay: Dict[str, np.ndarray] = {}
        rates_npay: Dict[str, np.ndarray] = {}
        raw_data_np = None
        raw_keys_np = None

        if not df_trmnat.empty:
            raw_data_np = df_trmnat.to_numpy()

            # 복합키 생성 (| 구분자)
            n_key_cols = min(18, len(df_trmnat.columns))
            key_arr = df_trmnat.iloc[:, :n_key_cols].fillna("").astype(str).to_numpy()
            raw_keys_np = np.array(["|".join(row) for row in key_arr])

            # 값 컬럼: 20번째부터 마지막-2까지
            if df_trmnat.shape[1] > 22:
                val_start = 20
                val_end = df_trmnat.shape[1] - 2
                rate_arr = df_trmnat.iloc[:, val_start:val_end].to_numpy(dtype=np.float64)

                for key, rate_row in zip(raw_keys_np, rate_arr):
                    rates_pay[key] = rate_row

        driver = df_driver.to_numpy() if not df_driver.empty else np.array([])

        return LapseTable(
            rates_pay=rates_pay,
            rates_npay=rates_npay,
            driver_config=driver,
            raw_data=raw_data_np,
            raw_keys=raw_keys_np,
        )

    def _load_expense(self, params: Optional[tuple]) -> ExpenseTable:
        """사업비율 데이터를 로딩한다."""
        logger.info("사업비율 로딩")
        # 사업비율은 별도 가정 테이블에서 로딩
        # 현재는 빈 테이블 반환 (향후 확장)
        return ExpenseTable()

    def _load_interest(self, params: Optional[tuple]) -> InterestRate:
        """금리 커브를 로딩한다."""
        logger.info("금리 로딩")
        # 금리 커브는 별도 테이블/파일에서 로딩
        # 현재는 빈 금리 반환 (향후 확장)
        return InterestRate()

    def _load_skew(self, params: Optional[tuple]) -> SkewTable:
        """왜도 데이터를 로딩한다."""
        logger.info("왜도 로딩")

        try:
            df_skew = self.reader.fetch_data("IA_T_SKEW", ())
        except (KeyError, Exception):
            logger.warning("IA_T_SKEW 쿼리 실패, 빈 왜도 테이블 반환")
            return SkewTable()

        rates: Dict[str, np.ndarray] = {}
        raw_data_np = None
        raw_keys_np = None

        if not df_skew.empty:
            raw_data_np = df_skew.to_numpy()

            n_key_cols = min(17, len(df_skew.columns))
            key_arr = df_skew.iloc[:, :n_key_cols].fillna("").astype(str).to_numpy()
            raw_keys_np = np.array(["|".join(row) for row in key_arr])

            # 왜도 값: 17~40번째 컬럼 (24개월분)
            if df_skew.shape[1] > 40:
                val_arr = df_skew.iloc[:, 17:41].to_numpy(dtype=np.float64)
                for key, val_row in zip(raw_keys_np, val_arr):
                    rates[key] = val_row

        return SkewTable(rates=rates, raw_data=raw_data_np, raw_keys=raw_keys_np)

    def _load_reserve(self, params: Optional[tuple], mp_ids: Optional[np.ndarray] = None) -> ReserveTable:
        """준비금(V) 테이블을 로딩한다.

        DB에서 vend_rsvamt1 ~ vend_rsvamt120 pivot 컬럼을 읽어
        (n_points, 120) 2D numpy 배열로 변환한다.
        """
        logger.info("준비금(V) 테이블 로딩")
        max_years = 120

        try:
            df = self.reader.fetch_data("II_RSVAMT_BAS", params or ())
        except (KeyError, Exception):
            logger.warning("II_RSVAMT_BAS 쿼리 실패, 빈 준비금 테이블 반환")
            n = len(mp_ids) if mp_ids is not None else 0
            return ReserveTable(v_end=np.zeros((n, max_years), dtype=np.float64), max_years=max_years)

        if df.empty:
            n = len(mp_ids) if mp_ids is not None else 0
            return ReserveTable(v_end=np.zeros((n, max_years), dtype=np.float64), max_years=max_years)

        # vend_rsvamt 컬럼 추출 (vend_rsvamt1 ~ vend_rsvamt120)
        v_cols = []
        for y in range(1, max_years + 1):
            col_name = f"vend_rsvamt{y}"
            # 대소문자 무관 매칭
            matched = [c for c in df.columns if c.lower() == col_name.lower()]
            if matched:
                v_cols.append(matched[0])
            else:
                v_cols.append(None)

        # 2D 배열 구축
        n_rows = len(df)
        v_end = np.zeros((n_rows, max_years), dtype=np.float64)
        for idx, col in enumerate(v_cols):
            if col is not None:
                v_end[:, idx] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()

        # mp_id 기준 정렬/매칭
        id_col = None
        for candidate in ["INFRC_IDNO", "mp_id", "MP_ID"]:
            if candidate in df.columns:
                id_col = candidate
                break

        if mp_ids is not None and id_col is not None:
            df_ids = df[id_col].to_numpy()
            # mp_ids 순서에 맞게 재정렬
            id_to_idx = {mid: i for i, mid in enumerate(df_ids)}
            reordered = np.zeros((len(mp_ids), max_years), dtype=np.float64)
            for i, mid in enumerate(mp_ids):
                if mid in id_to_idx:
                    reordered[i] = v_end[id_to_idx[mid]]
            v_end = reordered

        return ReserveTable(v_end=v_end, max_years=max_years)

    def _load_beprd_defry_rt(self, params: Optional[tuple]):
        """경과년도별 지급률을 로딩한다.

        Returns:
            (rates_dict, raw_data, raw_keys)
        """
        logger.info("경과년도별 지급률 로딩")

        try:
            df = self.reader.fetch_data("IA_R_BEPRD_DEFRY_RT", ())
        except (KeyError, Exception):
            logger.warning("IA_R_BEPRD_DEFRY_RT 쿼리 실패, 빈 dict 반환")
            return {}, None, None

        rates: Dict[str, np.ndarray] = {}
        raw_data_np = None
        raw_keys_np = None

        if not df.empty:
            raw_data_np = df.to_numpy()

            n_key_cols = min(18, len(df.columns))
            key_arr = df.iloc[:, :n_key_cols].fillna("").astype(str).to_numpy()
            raw_keys_np = np.array(["|".join(row) for row in key_arr])

            if df.shape[1] > 20:
                val_start = 18
                val_end = df.shape[1] - 2
                val_arr = df.iloc[:, val_start:val_end].to_numpy(dtype=np.float64)
                for key, val_row in zip(raw_keys_np, val_arr):
                    rates[key] = val_row

        return rates, raw_data_np, raw_keys_np
