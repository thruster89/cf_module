"""
가정 사전 해석 모듈

배치 처리 전에 모든 MP에 대한 가정 키를 사전 해석한다.
결과인 PreResolvedRates는 순수 numpy 배열만 포함하여
ProcessPoolExecutor의 pickle 직렬화가 가능하다.

기존 문제:
- AssumptionKeyBuilder가 reader(DB 연결)를 필요로 함
- reader는 pickle 불가 -> 병렬 처리 시 DB mode 사용 불가
- 대안인 stub mode는 4중 Python 루프 -> 극도로 느림

해결:
- 배치 전에 모든 MP에 대해 키 구축 + 매칭을 1회 수행
- 결과를 numpy 배열로 저장 -> subprocess에 전달 가능
- 프로젝션 시 dict 탐색/키 빌드 없이 직접 인덱싱
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from cf_module.config import CFConfig
from cf_module.data.assumptions import AssumptionSet
from cf_module.data.model_point import ModelPointSet
from cf_module.io.reader import DataReader
from cf_module.utils.logger import get_logger

logger = get_logger("pre_resolve")


@dataclass
class PreResolvedRates:
    """사전 해석된 가정 비율 (reader 불필요, pickle 가능)

    Attributes:
        lapse_pay: (n_points, n_dur_cols) 납입기간 해약률
        lapse_npay: (n_points, n_dur_cols) 납입후 해약률
        n_lapse_dur_cols: 해약률 경과년수 컬럼 수
        skew_vals: (n_points, 24) 왜도 값 (24개월분)
        skew_matched: (n_points,) bool -- 매칭 성공 여부
        beprd_rates: (n_risks, n_val_cols) BEPRD 경과년도별 지급률
    """

    lapse_pay: np.ndarray
    lapse_npay: np.ndarray
    n_lapse_dur_cols: int
    skew_vals: np.ndarray
    skew_matched: np.ndarray
    beprd_rates: Optional[np.ndarray] = None

    def slice(self, start: int, end: int) -> "PreResolvedRates":
        """청크 분할용 슬라이싱. beprd_rates는 공유(슬라이싱 불필요)."""
        return PreResolvedRates(
            lapse_pay=self.lapse_pay[start:end],
            lapse_npay=self.lapse_npay[start:end],
            n_lapse_dur_cols=self.n_lapse_dur_cols,
            skew_vals=self.skew_vals[start:end],
            skew_matched=self.skew_matched[start:end],
            beprd_rates=self.beprd_rates,
        )


def pre_resolve_all(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    reader: DataReader,
    config: CFConfig,
) -> PreResolvedRates:
    """배치 처리 전에 모든 가정 키를 사전 해석한다.

    Args:
        mp: 전체 Model Point
        assumptions: 가정 데이터
        reader: DataReader (DB 연결 -- 이 함수에서만 사용)
        config: 전역 설정

    Returns:
        PreResolvedRates (순수 numpy, pickle 가능)
    """
    logger.info(f"가정 사전 해석 시작: {mp.n_points}건")

    lapse_pay, lapse_npay, n_dur_cols = _pre_resolve_lapse(
        mp, assumptions, reader, config
    )
    skew_vals, skew_matched = _pre_resolve_skew(
        mp, assumptions, reader, config
    )
    beprd_rates = _pre_resolve_beprd(
        mp, assumptions, reader, config
    )

    logger.info("가정 사전 해석 완료")

    return PreResolvedRates(
        lapse_pay=lapse_pay,
        lapse_npay=lapse_npay,
        n_lapse_dur_cols=n_dur_cols,
        skew_vals=skew_vals,
        skew_matched=skew_matched,
        beprd_rates=beprd_rates,
    )


def _pre_resolve_lapse(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    reader: DataReader,
    config: CFConfig,
) -> tuple:
    """해약률 키를 사전 해석한다.

    Returns:
        (lapse_pay, lapse_npay, n_dur_cols)
        - lapse_pay: (n_points, n_dur_cols) 납입기간 해약률
        - lapse_npay: (n_points, n_dur_cols) 납입후 해약률
        - n_dur_cols: 경과년수 컬럼 수
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    n = mp.n_points
    lapse = assumptions.lapse

    if lapse.raw_data is None or lapse.raw_keys is None:
        return (
            np.zeros((n, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
            0,
        )

    raw_data = lapse.raw_data
    raw_keys = lapse.raw_keys

    # 값 컬럼 수 (20번째부터 마지막-2까지)
    n_dur_cols = raw_data.shape[1] - 22
    if n_dur_cols <= 0:
        return (
            np.zeros((n, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
            0,
        )

    assm_div_vals = (
        mp.assm_div_vals
        if mp.assm_div_vals is not None
        else np.full((n, 15), "", dtype=object)
    )

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)

    # 전체 MP에 대해 키 구축 (1회 호출, 배치)
    logger.info("해약률 키 구축 중...")
    keys_pay, _ = key_builder.build_keys_for_type(
        "해지율", mp.product_cd, mp.cls_cd, assm_div_vals, pay_type="1"
    )
    keys_npay, _ = key_builder.build_keys_for_type(
        "해지율", mp.product_cd, mp.cls_cd, assm_div_vals, pay_type="2"
    )

    # O(1) 해시맵 구축
    key_to_idx = {}
    for i, k in enumerate(raw_keys):
        if k not in key_to_idx:
            key_to_idx[k] = i

    # unique 키 기준 배치 매칭 (동일 키 MP들은 한번만 매칭)
    unique_pay, inv_pay = np.unique(keys_pay, return_inverse=True)
    unique_npay, inv_npay = np.unique(keys_npay, return_inverse=True)

    unique_pay_rates = np.zeros((len(unique_pay), n_dur_cols), dtype=np.float64)
    for i, k in enumerate(unique_pay):
        idx = key_to_idx.get(k, -1)
        if idx >= 0:
            unique_pay_rates[i] = raw_data[idx, 20:-2].astype(np.float64)

    unique_npay_rates = np.zeros((len(unique_npay), n_dur_cols), dtype=np.float64)
    for i, k in enumerate(unique_npay):
        idx = key_to_idx.get(k, -1)
        if idx >= 0:
            unique_npay_rates[i] = raw_data[idx, 20:-2].astype(np.float64)

    # inverse index로 전체 MP에 매핑
    lapse_pay = unique_pay_rates[inv_pay]
    lapse_npay = unique_npay_rates[inv_npay]

    n_matched_pay = int(np.sum(np.any(lapse_pay != 0, axis=1)))
    n_matched_npay = int(np.sum(np.any(lapse_npay != 0, axis=1)))
    logger.info(
        f"해약률 매칭 완료: 납입기간 {n_matched_pay}/{n}건, "
        f"납입후 {n_matched_npay}/{n}건"
    )

    return lapse_pay, lapse_npay, n_dur_cols


def _pre_resolve_skew(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    reader: DataReader,
    config: CFConfig,
) -> tuple:
    """왜도 키를 사전 해석한다.

    Returns:
        (skew_vals, skew_matched)
        - skew_vals: (n_points, 24)
        - skew_matched: (n_points,) bool
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    n = mp.n_points
    skew_table = assumptions.skew
    default_skew = np.full(24, 1.0 / 12.0, dtype=np.float64)

    if skew_table.raw_data is None or skew_table.raw_keys is None:
        skew_vals = np.tile(default_skew, (n, 1))
        return skew_vals, np.zeros(n, dtype=bool)

    raw_data = skew_table.raw_data
    raw_keys = skew_table.raw_keys

    assm_div_vals = (
        mp.assm_div_vals
        if mp.assm_div_vals is not None
        else np.full((n, 15), "", dtype=object)
    )

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)

    # 전체 MP에 대해 키 구축
    logger.info("왜도 키 구축 중...")
    keys, _ = key_builder.build_keys_for_type(
        "스큐", mp.product_cd, mp.cls_cd, assm_div_vals
    )

    # 해시맵 매칭
    key_to_idx = {}
    for i, k in enumerate(raw_keys):
        if k not in key_to_idx:
            key_to_idx[k] = i

    # unique 키 기준 배치 매칭
    unique_keys, inv = np.unique(keys, return_inverse=True)
    unique_skew = np.tile(default_skew, (len(unique_keys), 1))
    unique_matched = np.zeros(len(unique_keys), dtype=bool)

    for i, k in enumerate(unique_keys):
        idx = key_to_idx.get(k, -1)
        if idx >= 0:
            unique_skew[i] = raw_data[idx, 17:41].astype(np.float64)
            unique_matched[i] = True

    skew_vals = unique_skew[inv]
    skew_matched = unique_matched[inv]

    n_matched = int(np.sum(skew_matched))
    logger.info(f"왜도 매칭 완료: {n_matched}/{n}건")

    return skew_vals, skew_matched


def _pre_resolve_beprd(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    reader: DataReader,
    config: CFConfig,
) -> Optional[np.ndarray]:
    """BEPRD(경과년도별 지급률) 키를 사전 해석한다.

    대표 MP(i=0) 기준으로 사전 계산한다.
    (_map_mortality_db가 i=0만 처리하므로 동일 범위)

    Returns:
        (n_risks, n_val_cols) 또는 None
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    if assumptions.beprd_raw_keys is None or assumptions.beprd_raw_data is None:
        return None

    mortality = assumptions.mortality
    rsk_rt_cd_list = mortality.rsk_rt_cd
    if len(rsk_rt_cd_list) == 0:
        return None

    n = mp.n_points
    beprd_raw_data = assumptions.beprd_raw_data
    beprd_raw_keys = assumptions.beprd_raw_keys

    n_val_cols = beprd_raw_data.shape[1] - 20
    if n_val_cols <= 0:
        return None

    assm_div_vals = (
        mp.assm_div_vals
        if mp.assm_div_vals is not None
        else np.full((n, 15), "", dtype=object)
    )

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)

    logger.info("BEPRD 키 구축 중...")
    keys, _ = key_builder.build_keys_for_type(
        "경과년도별지급률",
        mp.product_cd[0:1],
        mp.cls_cd[0:1],
        assm_div_vals[0:1, :],
        rsk_rt_cd_list=rsk_rt_cd_list,
    )

    # 해시맵 매칭
    key_to_idx = {k: i for i, k in enumerate(beprd_raw_keys)}

    n_risks = len(rsk_rt_cd_list)
    result = np.ones((n_risks, n_val_cols), dtype=np.float64)
    for risk_idx, key in enumerate(keys):
        idx = key_to_idx.get(key, -1)
        if idx >= 0:
            result[risk_idx, :] = beprd_raw_data[idx, 18:-2].astype(np.float64)

    n_matched = int(np.sum(np.any(result != 1.0, axis=1)))
    logger.info(f"BEPRD 매칭 완료: {n_matched}/{n_risks}건")

    return result
