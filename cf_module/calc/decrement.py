"""
탈퇴율(Decrement) 모듈

사망률(qx), 해약률(wx), 실효율 등 탈퇴율을 계산하고
생존확률(tpx), 탈퇴자수를 산출한다.

실제 DB 키 매칭 기반:
- 위험률: MortalityKeyBuilder + BEPRD_DEFRY_RT + 월변환
- 해약률: AssumptionKeyBuilder('해지율') + 납입기간 분기
- 스큐: AssumptionKeyBuilder('스큐') + 24개월 분기

모든 계산은 numpy 2D 배열 기반: shape (n_points, n_steps)
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from cf_module.calc.timing import TimingResult
from cf_module.config import CFConfig, ScenarioConfig
from cf_module.data.assumptions import AssumptionSet, MortalityTable, SkewTable, LapseTable
from cf_module.data.model_point import ModelPointSet
from cf_module.data.pre_resolve import PreResolvedRates

MONTHS_IN_YEAR = 12


@dataclass
class DecrementResult:
    """탈퇴율 결과

    모든 배열: shape (n_points, n_steps)

    Attributes:
        qx_annual: 연간 사망률
        qx_monthly: 월간 사망률
        wx_annual: 연간 해약률
        wx_monthly: 월간 해약률
        dx_monthly: 월간 총 탈퇴율 (사망+해약)
        tpx: 기시 생존확률 (t시점 초 기준)
        d_death: 사망 탈퇴자 비율
        d_lapse: 해약 탈퇴자 비율
        d_survive: 생존자 비율 (기말)
        qx_be_by_risk: (n_steps, n_risks) 위험률코드별 BE 월간위험률
        rsk_rt_cd: (n_risks,) 위험률코드 목록
        mm_trf_way_cd: (n_risks,) 월변환방식
        skew: (n_steps,) 스큐 값
    """
    qx_annual: np.ndarray
    qx_monthly: np.ndarray
    wx_annual: np.ndarray
    wx_monthly: np.ndarray
    dx_monthly: np.ndarray
    tpx: np.ndarray
    d_death: np.ndarray
    d_lapse: np.ndarray
    d_survive: np.ndarray
    qx_be_by_risk: Optional[np.ndarray] = None      # (n_steps, n_risks) BE 월간위험률
    rsk_rt_cd: Optional[np.ndarray] = None            # (n_risks,) 위험률코드
    mm_trf_way_cd: Optional[np.ndarray] = None        # (n_risks,) 월변환방식
    skew: Optional[np.ndarray] = None                 # (n_steps,) 스큐
    qx_raw_by_risk: Optional[np.ndarray] = None       # (n_steps, n_risks) 원수위험률 (BE 적용 전)
    qx_be_annual_by_risk: Optional[np.ndarray] = None # (n_steps, n_risks) BE 연간위험률 (월변환 전)


def build_decrement(
    mp: ModelPointSet,
    timing: TimingResult,
    assumptions: AssumptionSet,
    scenario: ScenarioConfig,
    reader=None,
    config: Optional[CFConfig] = None,
    pre_resolved: Optional[PreResolvedRates] = None,
) -> DecrementResult:
    """탈퇴율을 산출한다.

    3가지 모드:
    1. pre_resolved 모드: 사전 해석된 비율 사용 (벡터화, 병렬 가능)
    2. DB 모드: reader를 통한 실시간 키 빌드 (순차 전용)
    3. stub 모드: 범용 매핑 (DB 미사용 시 fallback)

    Args:
        mp: Model Point
        timing: 시간축
        assumptions: 가정 데이터
        scenario: 시나리오 설정 (충격 배수 등)
        reader: DataReader (DB 모드에서 키 빌더 사용 시)
        config: CFConfig (DB 모드에서 키 빌더 사용 시)
        pre_resolved: 사전 해석된 비율 (벡터화 모드)

    Returns:
        DecrementResult
    """
    n = mp.n_points
    s = timing.n_steps

    if s == 0:
        empty = np.zeros((n, 0), dtype=np.float64)
        return DecrementResult(
            qx_annual=empty, qx_monthly=empty,
            wx_annual=empty, wx_monthly=empty,
            dx_monthly=empty, tpx=empty,
            d_death=empty, d_lapse=empty, d_survive=empty,
        )

    has_raw_mortality = (
        assumptions.mortality.raw_val is not None
        and config is not None
    )
    use_pre_resolved = pre_resolved is not None and has_raw_mortality
    use_db_mode = (
        reader is not None
        and has_raw_mortality
        and not use_pre_resolved
    )

    # -- 사망률 매핑 --
    qx_raw_by_risk = None
    qx_be_annual_by_risk = None
    if use_pre_resolved or use_db_mode:
        beprd_override = pre_resolved.beprd_rates if use_pre_resolved else None
        qx_monthly, qx_be_by_risk, rsk_rt_cd_arr, mm_trf_arr, qx_raw_by_risk, qx_be_annual_by_risk = _map_mortality_db(
            mp, timing, assumptions, reader, config,
            beprd_override=beprd_override,
        )
        qx_annual = np.tile(np.sum(qx_be_annual_by_risk, axis=1), (n, 1))
    else:
        qx_annual = _map_mortality(mp, timing, assumptions.mortality, scenario)
        qx_monthly = _annual_to_monthly(qx_annual)
        qx_be_by_risk = None
        rsk_rt_cd_arr = None
        mm_trf_arr = None

    # -- 해약률 매핑 --
    if pre_resolved is not None:
        wx_annual = _map_lapse_vectorized(mp, timing, pre_resolved)
    elif use_db_mode:
        wx_annual = _map_lapse_db(mp, timing, assumptions, reader, config)
    else:
        wx_annual = _map_lapse(mp, timing, assumptions.lapse, assumptions.skew, scenario)
    wx_monthly = _annual_to_monthly(wx_annual)

    # -- 스큐 매핑 --
    skew_arr = None
    if pre_resolved is not None:
        skew_arr = _map_skew_vectorized(mp, timing, pre_resolved)
    elif use_db_mode:
        skew_arr = _map_skew_db(mp, timing, assumptions, reader, config)

    # 시나리오 배수 적용
    if use_pre_resolved or use_db_mode:
        qx_monthly *= scenario.mortality_multiplier
    # stub 모드는 이미 _map_mortality에서 적용

    wx_monthly *= scenario.lapse_multiplier

    # 보험기간 외 마스킹
    qx_monthly = np.where(timing.is_in_force, qx_monthly, 0.0)
    wx_monthly = np.where(timing.is_in_force, wx_monthly, 0.0)

    # -- 총 탈퇴율 --
    dx_monthly = 1.0 - (1.0 - qx_monthly) * (1.0 - wx_monthly)
    dx_monthly = np.clip(dx_monthly, 0.0, 1.0)

    # -- 생존확률: tpx[t] = prod(1 - dx[0:t]) --
    survive_monthly = 1.0 - dx_monthly
    # tpx[t]는 t시점 초(BOT) 생존확률 → t=0은 1.0
    tpx = np.ones((n, s), dtype=np.float64)
    if s > 1:
        tpx[:, 1:] = np.cumprod(survive_monthly[:, :-1], axis=1)

    # -- 탈퇴자 비율 --
    d_death = tpx * qx_monthly
    d_lapse = tpx * (1.0 - qx_monthly) * wx_monthly
    d_survive = tpx * survive_monthly

    return DecrementResult(
        qx_annual=qx_annual,
        qx_monthly=qx_monthly,
        wx_annual=wx_annual,
        wx_monthly=wx_monthly,
        dx_monthly=dx_monthly,
        tpx=tpx,
        d_death=d_death,
        d_lapse=d_lapse,
        d_survive=d_survive,
        qx_be_by_risk=qx_be_by_risk,
        rsk_rt_cd=rsk_rt_cd_arr,
        mm_trf_way_cd=mm_trf_arr,
        skew=skew_arr,
        qx_raw_by_risk=qx_raw_by_risk,
        qx_be_annual_by_risk=qx_be_annual_by_risk,
    )


def build_pricing_decrement(
    mp: ModelPointSet,
    timing: TimingResult,
    assumptions: AssumptionSet,
    scenario: ScenarioConfig,
    reader=None,
    config: Optional[CFConfig] = None,
    pre_resolved: Optional[PreResolvedRates] = None,
    pricing_lapse: Optional[np.ndarray] = None,
) -> DecrementResult:
    """Pricing 전용 탈퇴율을 산출한다.

    예정위험률(IR_)만 사용하며, BEPRD(IA_)/스큐(IA_)는 사용하지 않는다.
    - 사망률: IR_ 기반 원수위험률 (BEPRD 미적용)
    - 해약률: pricing_lapse가 주어지면 예정해지율 사용, 없으면 0
    - 스큐: 없음

    Args:
        mp: Model Point
        timing: 시간축
        assumptions: 가정 데이터
        scenario: 시나리오 설정
        reader: DataReader (DB 모드)
        config: CFConfig
        pre_resolved: 사전 해석된 비율 (사용하지 않음, 인터페이스 호환용)
        pricing_lapse: 예정해지율 (n_points, n_steps). 상품유형별 예정해지율.
                       None이면 해약률=0.

    Returns:
        DecrementResult
    """
    n = mp.n_points
    s = timing.n_steps

    if s == 0:
        empty = np.zeros((n, 0), dtype=np.float64)
        return DecrementResult(
            qx_annual=empty, qx_monthly=empty,
            wx_annual=empty, wx_monthly=empty,
            dx_monthly=empty, tpx=empty,
            d_death=empty, d_lapse=empty, d_survive=empty,
        )

    has_raw_mortality = (
        assumptions.mortality.raw_val is not None
        and config is not None
    )

    # -- 사망률 매핑 (IR_ 기반, BEPRD 미적용) --
    qx_raw_by_risk = None
    qx_be_annual_by_risk = None
    if has_raw_mortality:
        qx_monthly, qx_be_by_risk, rsk_rt_cd_arr, mm_trf_arr, qx_raw_by_risk, qx_be_annual_by_risk = _map_mortality_db(
            mp, timing, assumptions, reader, config,
            beprd_override=None,
            skip_beprd=True,
        )
        qx_annual = np.tile(np.sum(qx_be_annual_by_risk, axis=1), (n, 1))
    else:
        qx_annual = _map_mortality(mp, timing, assumptions.mortality, scenario)
        qx_monthly = _annual_to_monthly(qx_annual)
        qx_be_by_risk = None
        rsk_rt_cd_arr = None
        mm_trf_arr = None

    # 시나리오 배수 적용
    if has_raw_mortality:
        qx_monthly *= scenario.mortality_multiplier

    # 보험기간 외 마스킹
    qx_monthly = np.where(timing.is_in_force, qx_monthly, 0.0)

    # -- 해약률: 예정해지율이 주어지면 사용, 없으면 0 --
    if pricing_lapse is not None:
        wx_annual = pricing_lapse
        wx_monthly = _annual_to_monthly(wx_annual)
        wx_monthly = np.where(timing.is_in_force, wx_monthly, 0.0)
        wx_monthly *= scenario.lapse_multiplier
    else:
        wx_annual = np.zeros((n, s), dtype=np.float64)
        wx_monthly = np.zeros((n, s), dtype=np.float64)

    # -- 총 탈퇴율 --
    dx_monthly = 1.0 - (1.0 - qx_monthly) * (1.0 - wx_monthly)
    dx_monthly = np.clip(dx_monthly, 0.0, 1.0)

    # -- 생존확률: tpx[t] = prod(1 - dx[0:t]) --
    survive_monthly = 1.0 - dx_monthly
    tpx = np.ones((n, s), dtype=np.float64)
    if s > 1:
        tpx[:, 1:] = np.cumprod(survive_monthly[:, :-1], axis=1)

    # -- 탈퇴자 비율 --
    d_death = tpx * qx_monthly
    d_lapse = tpx * (1.0 - qx_monthly) * wx_monthly
    d_survive = tpx * survive_monthly

    return DecrementResult(
        qx_annual=qx_annual,
        qx_monthly=qx_monthly,
        wx_annual=wx_annual,
        wx_monthly=wx_monthly,
        dx_monthly=dx_monthly,
        tpx=tpx,
        d_death=d_death,
        d_lapse=d_lapse,
        d_survive=d_survive,
        qx_be_by_risk=qx_be_by_risk,
        rsk_rt_cd=rsk_rt_cd_arr,
        mm_trf_way_cd=mm_trf_arr,
        skew=None,
        qx_raw_by_risk=qx_raw_by_risk,
        qx_be_annual_by_risk=qx_be_annual_by_risk,
    )


def _annual_to_monthly(annual_rate: np.ndarray) -> np.ndarray:
    """연율을 월율로 변환한다. 1 - (1 - q)^(1/12)"""
    return 1.0 - np.power(np.maximum(1.0 - annual_rate, 0.0), 1.0 / MONTHS_IN_YEAR)


# =========================================================================
# DB 모드: 실제 키 매칭 기반 매핑
# =========================================================================

def _map_mortality_db(
    mp: ModelPointSet,
    timing: TimingResult,
    assumptions: AssumptionSet,
    reader,
    config: CFConfig,
    beprd_override: Optional[np.ndarray] = None,
    skip_beprd: bool = False,
):
    """실제 DB 키 매칭 기반 위험률 매핑 (qx_read.py + qx_rate_table.py 로직)

    Returns:
        (qx_monthly, qx_be_by_risk, rsk_rt_cd, mm_trf_way_cd, qx_raw_by_risk, qx_be_annual_by_risk)
        - qx_monthly: (n_points, n_steps) 총 월간 사망률
        - qx_be_by_risk: (n_steps, n_risks) 위험률코드별 BE 월간위험률
        - rsk_rt_cd: (n_risks,) 위험률코드 목록
        - mm_trf_way_cd: (n_risks,) 월변환방식
        - qx_raw_by_risk: (n_steps, n_risks) 원수위험률 (BE 적용 전)
        - qx_be_annual_by_risk: (n_steps, n_risks) BE 연간위험률 (월변환 전)
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder, MortalityKeyBuilder

    mortality = assumptions.mortality
    n = mp.n_points
    s = timing.n_steps

    # 단건 처리 (i=0 기준, 다건 확장 가능)
    i = 0
    age = int(mp.age_at_entry[i])
    bterm = int(mp.bterm[i])
    duration_values = timing.duration_years[i, :].astype(int)

    # 1. MortalityKeyBuilder로 복합키 구축
    rsk_rt_div_vals = mp.rsk_rt_div_vals if mp.rsk_rt_div_vals is not None else np.full((n, 10), "", dtype=object)
    risk_keys, range_qx_code, range_qx_info = MortalityKeyBuilder.build_risk_keys(
        mortality.raw_chr, rsk_rt_div_vals[i:i+1, :]
    )

    # 2. match_rates
    rsk_rt = MortalityKeyBuilder.match_rates(
        risk_keys, range_qx_info, mortality.raw_val,
        age, bterm, duration_values,
    )
    # rsk_rt: (n_steps, n_risks)

    # 3. BEPRD_DEFRY_RT 매핑
    rsk_rt_cd_list = mortality.rsk_rt_cd
    if skip_beprd:
        # Pricing 모드: BEPRD 미적용, 원수위험률 그대로 사용
        beprd = np.ones((len(duration_values), len(rsk_rt_cd_list)), dtype=np.float64)
    elif beprd_override is not None:
        # 사전 해석된 BEPRD 사용: duration 인덱싱만 수행
        dur_idx = np.clip(duration_values - 1, 0, beprd_override.shape[1] - 1)
        beprd = beprd_override[:, dur_idx].T  # (n_steps, n_risks)
    elif reader is not None:
        beprd = _get_beprd_for_risks(
            mp, assumptions, reader, config, rsk_rt_cd_list, duration_values, i
        )
    else:
        beprd = np.ones((len(duration_values), len(rsk_rt_cd_list)), dtype=np.float64)
    # beprd: (n_steps, n_risks) 또는 ones

    # 4. rsk_rt_be = rsk_rt * BEPRD_DEFRY_RT
    rsk_rt_be = rsk_rt * beprd

    # 5. 월변환 (MM_TRF_WAY_CD별)
    mm_trf_raw = range_qx_info[:, 2]  # (n_risks,)
    # int/string 혼용 대응: 안전하게 int 변환
    mm_trf = np.array([int(x) if x is not None and str(x).strip() else 0 for x in mm_trf_raw])
    c1 = mm_trf == 1   # 연률 → 월률: 1-(1-q)^(1/12)
    c2 = mm_trf == 2   # 월율/12

    rsk_rt_be_monthly = rsk_rt_be.copy()
    if np.any(c1):
        rsk_rt_be_monthly[:, c1] = 1.0 - (1.0 - rsk_rt_be[:, c1]) ** (1.0 / 12.0)
    if np.any(c2):
        rsk_rt_be_monthly[:, c2] = rsk_rt_be[:, c2] / 12.0

    # 6. DEAD_RT_DVCD 기준 합산 → 총 사망률
    dead_rt_dvcd = range_qx_info[:, 3] if range_qx_info.shape[1] > 3 else None
    qx_total = np.sum(rsk_rt_be_monthly, axis=1)  # (n_steps,)

    # (n_points, n_steps)로 확장
    qx_monthly = np.tile(qx_total, (n, 1))
    qx_monthly = np.clip(qx_monthly, 0.0, 1.0)

    # qx_annual: 총 연간 사망률 (BE 적용 후, 월변환 전 합산)
    qx_annual = np.tile(np.sum(rsk_rt_be, axis=1), (n, 1))

    return qx_monthly, rsk_rt_be_monthly, rsk_rt_cd_list, mm_trf, rsk_rt, rsk_rt_be


def _get_beprd_for_risks(
    mp, assumptions, reader, config, rsk_rt_cd_list, duration_values, point_idx=0
):
    """위험별 BEPRD_DEFRY_RT를 조회한다."""
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    n_steps = len(duration_values)
    n_risks = len(rsk_rt_cd_list)

    # BEPRD raw 데이터가 없으면 1로 채움
    if assumptions.beprd_raw_keys is None or assumptions.beprd_raw_data is None:
        return np.ones((n_steps, n_risks), dtype=np.float64)

    # AssumptionKeyBuilder로 BEPRD 키 구축
    assm_div_vals = mp.assm_div_vals if mp.assm_div_vals is not None else np.full((mp.n_points, 15), "", dtype=object)

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)
    keys, resolved = key_builder.build_keys_for_type(
        "경과년도별지급률",
        mp.product_cd[point_idx:point_idx+1],
        mp.cls_cd[point_idx:point_idx+1],
        assm_div_vals[point_idx:point_idx+1, :],
        rsk_rt_cd_list=rsk_rt_cd_list,
    )
    # keys: (n_risks,)

    # raw_keys에서 매칭
    beprd_find_keys = assumptions.beprd_raw_keys
    beprd_raw_data = assumptions.beprd_raw_data

    n_val_cols = beprd_raw_data.shape[1] - 20  # 키 18열 + 후미 2열 제외
    if n_val_cols <= 0:
        return np.ones((n_steps, n_risks), dtype=np.float64)

    result = np.ones((n_risks, n_val_cols), dtype=np.float64)
    for risk_idx, key in enumerate(keys):
        match_idx = np.where(beprd_find_keys == key)[0]
        if len(match_idx) > 0:
            result[risk_idx, :] = beprd_raw_data[match_idx[0], 18:-2].astype(np.float64)

    # duration_values로 인덱싱: (n_risks, max_dur) → (n_steps, n_risks)
    dur_idx = np.clip(duration_values - 1, 0, result.shape[1] - 1)
    beprd_out = result[:, dur_idx].T  # (n_steps, n_risks)

    return beprd_out


def _map_lapse_db(
    mp: ModelPointSet,
    timing: TimingResult,
    assumptions: AssumptionSet,
    reader,
    config: CFConfig,
) -> np.ndarray:
    """실제 DB 키 매칭 기반 해약률 매핑 (lapse.py 로직)

    Returns:
        wx_annual: (n_points, n_steps)
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    n = mp.n_points
    s = timing.n_steps
    wx = np.zeros((n, s), dtype=np.float64)

    lapse = assumptions.lapse
    if lapse.raw_data is None or lapse.raw_keys is None:
        return wx

    assm_div_vals = mp.assm_div_vals if mp.assm_div_vals is not None else np.full((n, 15), "", dtype=object)

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)

    for i in range(n):
        pterm_i = int(mp.pterm[i])
        in_force = timing.is_in_force[i, :]
        duration_values = timing.duration_years[i, :].astype(int)

        # 납입기간(pay_type='1') 키
        keys_pay, _ = key_builder.build_keys_for_type(
            "해지율",
            mp.product_cd[i:i+1],
            mp.cls_cd[i:i+1],
            assm_div_vals[i:i+1, :],
            pay_type="1",
        )
        # 납입후(pay_type='2') 키
        keys_npay, _ = key_builder.build_keys_for_type(
            "해지율",
            mp.product_cd[i:i+1],
            mp.cls_cd[i:i+1],
            assm_div_vals[i:i+1, :],
            pay_type="2",
        )

        assm_find_key = lapse.raw_keys
        raw_data = lapse.raw_data

        # 납입기간 해약률
        match1 = np.where(assm_find_key == keys_pay[0])[0]
        # 납입후 해약률
        match2 = np.where(assm_find_key == keys_npay[0])[0]

        if len(match1) > 0 and len(match2) > 0:
            lapse_rate_1 = raw_data[match1[0], 20:-2].astype(np.float64)
            lapse_rate_2 = raw_data[match2[0], 20:-2].astype(np.float64)

            # out-of-force 타임스텝 duration=0을 안전하게 처리
            dur_safe = np.maximum(duration_values, 1)

            # 납입기간/납입후 마스크 (in_force 내에서만)
            pay_mask = (dur_safe <= pterm_i) & in_force
            npay_mask = (dur_safe > pterm_i) & in_force

            # 납입기간 해약률: duration_year-1 인덱스
            pay_idx = np.clip(dur_safe - 1, 0, len(lapse_rate_1) - 1)
            wx[i, :] = np.where(pay_mask, lapse_rate_1[pay_idx], wx[i, :])

            # 납입후 해약률: (duration_year - pterm - 1) 인덱스
            npay_idx = np.clip(dur_safe - pterm_i - 1, 0, len(lapse_rate_2) - 1)
            wx[i, :] = np.where(npay_mask, lapse_rate_2[npay_idx], wx[i, :])

    return wx


def _map_skew_db(
    mp: ModelPointSet,
    timing: TimingResult,
    assumptions: AssumptionSet,
    reader,
    config: CFConfig,
) -> np.ndarray:
    """실제 DB 키 매칭 기반 스큐 매핑 (skew.py 로직)

    Returns:
        skew: (n_steps,) — 단건 기준
    """
    from cf_module.data.assm_key_builder import AssumptionKeyBuilder

    n = mp.n_points
    s = timing.n_steps
    skew_result = np.full(s, 1.0 / 12.0, dtype=np.float64)

    skew_table = assumptions.skew
    if skew_table.raw_data is None or skew_table.raw_keys is None:
        return skew_result

    assm_div_vals = mp.assm_div_vals if mp.assm_div_vals is not None else np.full((n, 15), "", dtype=object)

    key_builder = AssumptionKeyBuilder(reader, config.contract.assm_grp_id)

    # 단건 (i=0) 기준
    i = 0
    in_force = timing.is_in_force[i, :]
    dm = timing.duration_months[i, :].astype(int)

    keys, _ = key_builder.build_keys_for_type(
        "스큐",
        mp.product_cd[i:i+1],
        mp.cls_cd[i:i+1],
        assm_div_vals[i:i+1, :],
    )

    assm_find_key = skew_table.raw_keys
    raw_data = skew_table.raw_data

    match_idx = np.where(assm_find_key == keys[0])[0]
    if len(match_idx) > 0:
        skew_raw = raw_data[match_idx[0], 17:41].astype(np.float64)  # 24개월분

        # duration_month 기반 직접 인덱싱 (out-of-force 안전 처리)
        dm_safe = np.clip(dm, 1, 9999)  # 0 방지
        dm_idx = np.clip(dm_safe - 1, 0, len(skew_raw) - 1)
        within_24 = in_force & (dm >= 1) & (dm <= 24)
        skew_result = np.where(within_24, skew_raw[dm_idx], skew_result)

    return skew_result


# =========================================================================
# 기존 스텁 모드: 범용 매핑 (DB 미사용 시 fallback)
# =========================================================================

def _map_mortality(
    mp: ModelPointSet,
    timing: TimingResult,
    mortality: MortalityTable,
    scenario: ScenarioConfig,
) -> np.ndarray:
    """위험률을 시간축에 매핑한다 (범용 스텁 모드).

    기존 qx_read.py의 복합키 매칭 로직을 벡터화한다.
    위험률 특성코드에 따라:
      - 'A' (연령별): age 기반 매핑
      - 'S' (고정): 단일값 적용

    Returns:
        qx_annual: shape (n_points, n_steps)
    """
    n = mp.n_points
    s = timing.n_steps
    qx = np.zeros((n, s), dtype=np.float64)

    if len(mortality.rsk_rt_cd) == 0 or not mortality.rates:
        return qx

    for i in range(n):
        ages_i = timing.age[i, :]
        in_force_i = timing.is_in_force[i, :]

        for code_idx, code in enumerate(mortality.rsk_rt_cd):
            chr_cd = mortality.chr_cd[code_idx] if code_idx < len(mortality.chr_cd) else "A"
            revi = mortality.revi_ym[code_idx] if code_idx < len(mortality.revi_ym) else ""

            if chr_cd == "A":
                for t_idx in range(s):
                    if not in_force_i[t_idx]:
                        continue
                    age_key = str(int(ages_i[t_idx]))
                    for key, rate in mortality.rates.items():
                        if key.endswith(f"^{age_key}") and code in key:
                            qx[i, t_idx] = float(rate) if np.isscalar(rate) else float(rate)
                            break
            else:
                for key, rate in mortality.rates.items():
                    if code in key:
                        val = float(rate) if np.isscalar(rate) else float(rate)
                        qx[i, :] = np.where(in_force_i, val, 0.0)
                        break

            break

    qx *= scenario.mortality_multiplier
    return np.clip(qx, 0.0, 1.0)


def _map_lapse(
    mp: ModelPointSet,
    timing: TimingResult,
    lapse: LapseTable,
    skew: SkewTable,
    scenario: ScenarioConfig,
) -> np.ndarray:
    """해약률을 시간축에 매핑한다 (범용 스텁 모드).

    Returns:
        wx_annual: shape (n_points, n_steps)
    """
    n = mp.n_points
    s = timing.n_steps
    wx = np.zeros((n, s), dtype=np.float64)

    if not lapse.rates_pay:
        return wx

    for key, rate_arr in lapse.rates_pay.items():
        dur_years = timing.duration_years
        max_dur = len(rate_arr)
        dur_idx = np.clip(dur_years - 1, 0, max_dur - 1)
        wx = rate_arr[dur_idx]
        break

    wx *= scenario.lapse_multiplier
    return np.clip(wx, 0.0, 1.0)


# =========================================================================
# 벡터화 모드: PreResolvedRates 기반 (Python 루프 없음)
# =========================================================================

def _map_lapse_vectorized(
    mp: ModelPointSet,
    timing: TimingResult,
    pre_resolved: PreResolvedRates,
) -> np.ndarray:
    """벡터화된 해약률 매핑 (Python 루프 없음)

    pre_resolved.lapse_pay:  (n_points, max_dur)
    pre_resolved.lapse_npay: (n_points, max_dur)

    Returns:
        wx_annual: (n_points, n_steps)
    """
    n = mp.n_points
    s = timing.n_steps
    max_dur = pre_resolved.n_lapse_dur_cols

    if max_dur == 0:
        return np.zeros((n, s), dtype=np.float64)

    dur = timing.duration_years  # (n, s)
    pterm = mp.pterm[:, np.newaxis]  # (n, 1)
    in_force = timing.is_in_force  # (n, s)

    dur_safe = np.maximum(dur, 1)

    # 납입기간 / 납입후 마스크
    pay_mask = (dur_safe <= pterm) & in_force
    npay_mask = (dur_safe > pterm) & in_force

    # Duration 인덱스
    pay_idx = np.clip(dur_safe - 1, 0, max_dur - 1).astype(np.intp)
    npay_idx = np.clip(dur_safe - pterm - 1, 0, max_dur - 1).astype(np.intp)

    # Fancy indexing: 각 MP의 rate를 직접 인덱싱
    row_idx = np.arange(n)[:, np.newaxis]  # (n, 1) → broadcasts to (n, s)

    wx = np.zeros((n, s), dtype=np.float64)
    wx = np.where(pay_mask, pre_resolved.lapse_pay[row_idx, pay_idx], wx)
    wx = np.where(npay_mask, pre_resolved.lapse_npay[row_idx, npay_idx], wx)

    return wx


def _map_skew_vectorized(
    mp: ModelPointSet,
    timing: TimingResult,
    pre_resolved: PreResolvedRates,
) -> np.ndarray:
    """벡터화된 스큐 매핑 (Python 루프 없음)

    pre_resolved.skew_vals: (n_points, 24)

    Returns:
        skew: (n_points, n_steps)
    """
    n = mp.n_points
    s = timing.n_steps
    default_val = 1.0 / 12.0

    dm = timing.duration_months  # (n, s)
    in_force = timing.is_in_force  # (n, s)

    dm_safe = np.clip(dm, 1, 9999).astype(np.intp)
    dm_idx = np.clip(dm_safe - 1, 0, 23)  # 24개월 한도

    within_24 = in_force & (dm >= 1) & (dm <= 24)

    row_idx = np.arange(n)[:, np.newaxis]  # (n, 1)

    skew_result = np.full((n, s), default_val, dtype=np.float64)
    skew_result = np.where(
        within_24,
        pre_resolved.skew_vals[row_idx, dm_idx],
        skew_result,
    )

    return skew_result
