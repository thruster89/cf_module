"""
K-ICS (Korean Insurance Capital Standard) 산출물 모듈

지급여력비율 산출을 위한 요구자본, 가용자본을 계산한다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cf_module.projection.projector import ProjectionResult


@dataclass
class KICSResult:
    """K-ICS 산출 결과

    Attributes:
        scr_life: 생명·장기손해보험 위험액 (n_points,)
        scr_interest: 금리 위험액 (n_points,)
        scr_total: 총 요구자본 (n_points,)
        available_capital: 가용자본 (n_points,)
        solvency_ratio: 지급여력비율 (n_points,)
    """
    scr_life: np.ndarray
    scr_interest: np.ndarray
    scr_total: np.ndarray
    available_capital: np.ndarray
    solvency_ratio: np.ndarray


def calc_kics(
    result_base: ProjectionResult,
    result_shocked: ProjectionResult | None = None,
    mortality_shock: float = 0.15,
    lapse_shock: float = 0.30,
    interest_shock_bp: float = 50.0,
) -> KICSResult:
    """K-ICS 요구자본을 산출한다.

    표준방법 기준: 시나리오 충격 전후 BEL 차이로 요구자본 측정

    Args:
        result_base: 기본 시나리오 프로젝션 결과
        result_shocked: 충격 시나리오 프로젝션 결과 (None이면 간이 계산)
        mortality_shock: 사망률 충격 비율 (15%)
        lapse_shock: 해약률 충격 비율 (30%)
        interest_shock_bp: 금리 충격 (bp)

    Returns:
        KICSResult
    """
    n = result_base.n_points

    # -- 기본 시나리오 BEL --
    bel_base = (result_base.pv_benefit + result_base.pv_expense) - result_base.pv_premium

    if result_shocked is not None:
        # 충격 시나리오와의 차이
        bel_shocked = (
            (result_shocked.pv_benefit + result_shocked.pv_expense)
            - result_shocked.pv_premium
        )
        scr_life = np.maximum(bel_shocked - bel_base, 0.0)
        scr_interest = np.zeros(n, dtype=np.float64)  # 별도 금리 충격 시나리오 필요
    else:
        # 간이 계산: BEL × 충격비율
        scr_life = np.abs(bel_base) * mortality_shock
        scr_interest = np.abs(bel_base) * (interest_shock_bp / 10_000.0)

    # -- 총 요구자본 (단순 합산, 분산효과 미반영) --
    scr_total = np.sqrt(scr_life**2 + scr_interest**2)  # 제곱합 근사

    # -- 가용자본 (순자산 = 자산 - 부채) --
    # 간이: PV(보험료) 를 가용자본 근사로 사용
    available_capital = np.maximum(result_base.pv_premium - bel_base, 0.0)

    # -- 지급여력비율 --
    solvency_ratio = np.where(
        scr_total > 0,
        available_capital / scr_total,
        np.inf,
    )

    return KICSResult(
        scr_life=scr_life,
        scr_interest=scr_interest,
        scr_total=scr_total,
        available_capital=available_capital,
        solvency_ratio=solvency_ratio,
    )


def kics_to_df(result: KICSResult, mp_ids: np.ndarray) -> pd.DataFrame:
    """K-ICS 결과를 DataFrame으로 변환한다."""
    return pd.DataFrame({
        "mp_id": mp_ids,
        "scr_life": result.scr_life,
        "scr_interest": result.scr_interest,
        "scr_total": result.scr_total,
        "available_capital": result.available_capital,
        "solvency_ratio": result.solvency_ratio,
    })
