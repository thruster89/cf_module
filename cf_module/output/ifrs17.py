"""
IFRS17 산출물 모듈

BEL (Best Estimate Liability), RA (Risk Adjustment), CSM (Contractual Service Margin),
Loss Component 등을 산출한다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cf_module.calc.discount import calc_present_value
from cf_module.projection.projector import ProjectionResult


@dataclass
class IFRS17Result:
    """IFRS17 산출 결과

    Attributes:
        bel: Best Estimate Liability (n_points,)
        ra: Risk Adjustment (n_points,)
        csm: Contractual Service Margin (n_points,)
        loss_component: Loss Component (n_points,)
        is_onerous: 부담계약 여부 (n_points,)
        fulfilment_cf: Fulfilment CF = BEL + RA (n_points,)
    """
    bel: np.ndarray
    ra: np.ndarray
    csm: np.ndarray
    loss_component: np.ndarray
    is_onerous: np.ndarray
    fulfilment_cf: np.ndarray


def calc_ifrs17(
    result: ProjectionResult,
    ra_confidence_level: float = 0.75,
    ra_method: str = "cost_of_capital",
    coc_rate: float = 0.06,
) -> IFRS17Result:
    """IFRS17 측정값을 산출한다.

    Args:
        result: 프로젝션 결과
        ra_confidence_level: RA 신뢰수준 (기본 75%)
        ra_method: RA 산출방법 ("cost_of_capital" | "quantile")
        coc_rate: 자본비용률 (Cost of Capital 방식 사용 시)

    Returns:
        IFRS17Result
    """
    n = result.n_points

    # -- BEL: 미래 CF의 현가 (보험료 - 급부 - 사업비) --
    # BEL = PV(급부 + 사업비) - PV(보험료)
    # 주의: BEL은 부채이므로 양수 = 부채 증가
    pv_outflow = result.pv_benefit + result.pv_expense
    pv_inflow = result.pv_premium

    bel = pv_outflow - pv_inflow  # 양수면 부채

    # -- RA (Risk Adjustment) --
    ra = _calc_risk_adjustment(
        result, coc_rate, ra_method, ra_confidence_level
    )

    # -- Fulfilment CF --
    fulfilment_cf = bel + ra

    # -- CSM (Contractual Service Margin) --
    # 최초 인식 시: CSM = max(0, -fulfilment_cf)
    # fulfilment_cf < 0 이면 이익 → CSM = |fulfilment_cf|
    # fulfilment_cf >= 0 이면 손실 → CSM = 0, Loss Component 발생
    csm = np.maximum(-fulfilment_cf, 0.0)

    # -- Loss Component --
    loss_component = np.maximum(fulfilment_cf, 0.0)

    # -- 부담계약 여부 --
    is_onerous = fulfilment_cf > 0

    return IFRS17Result(
        bel=bel,
        ra=ra,
        csm=csm,
        loss_component=loss_component,
        is_onerous=is_onerous,
        fulfilment_cf=fulfilment_cf,
    )


def ifrs17_to_df(result: IFRS17Result, mp_ids: np.ndarray) -> pd.DataFrame:
    """IFRS17 결과를 DataFrame으로 변환한다."""
    return pd.DataFrame({
        "mp_id": mp_ids,
        "bel": result.bel,
        "ra": result.ra,
        "csm": result.csm,
        "loss_component": result.loss_component,
        "is_onerous": result.is_onerous,
        "fulfilment_cf": result.fulfilment_cf,
    })


def _calc_risk_adjustment(
    result: ProjectionResult,
    coc_rate: float,
    method: str,
    confidence_level: float,
) -> np.ndarray:
    """Risk Adjustment를 산출한다.

    Cost of Capital 방식:
        RA = CoC_rate × PV(SCR_t × v_t)
        SCR_t ≈ reserve_t × risk_margin_factor

    Args:
        result: 프로젝션 결과
        coc_rate: 자본비용률
        method: 산출방법
        confidence_level: 신뢰수준

    Returns:
        ra: (n_points,)
    """
    n = result.n_points
    s = result.n_steps

    if s == 0:
        return np.zeros(n, dtype=np.float64)

    if method == "cost_of_capital":
        # SCR ≈ 준비금 × 위험마진계수 (간이)
        risk_margin_factor = 0.04  # 4% 수준 (간이 추정)
        scr_t = result.reserve.v_end * risk_margin_factor

        # RA = CoC × PV(SCR)
        ra = coc_rate * calc_present_value(scr_t, result.discount.discount_factor)
        return np.maximum(ra, 0.0)

    elif method == "quantile":
        # 분위수 방식 (간이): BEL의 일정 비율
        quantile_factor = _confidence_to_factor(confidence_level)
        return np.abs(result.pv_benefit) * quantile_factor

    return np.zeros(n, dtype=np.float64)


def _confidence_to_factor(confidence_level: float) -> float:
    """신뢰수준을 위험마진 팩터로 변환한다 (간이)."""
    # 정규분포 기반 근사
    factors = {
        0.50: 0.00,
        0.60: 0.02,
        0.65: 0.03,
        0.70: 0.04,
        0.75: 0.05,
        0.80: 0.07,
        0.85: 0.09,
        0.90: 0.12,
        0.95: 0.18,
        0.99: 0.30,
    }
    # 가장 가까운 키 선택
    closest = min(factors.keys(), key=lambda k: abs(k - confidence_level))
    return factors[closest]
