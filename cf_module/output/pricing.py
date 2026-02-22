"""
가격산출(Pricing) 모듈

손익분석, 적정보험료 역산, 손해율 등을 산출한다.
Pricing 모드에서는 IR_(예정위험률) + IP_(상품정보)만 사용하며,
IA_(해약률/스큐/BEPRD) 가정 쿼리는 사용하지 않는다.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from cf_module.calc.discount import calc_present_value_yearly
from cf_module.projection.projector import ProjectionResult


@dataclass
class PricingResult:
    """가격산출 결과

    Attributes:
        profit_margin: 이익률 (n_points,)
        loss_ratio: 손해율 (급부/보험료) (n_points,)
        expense_ratio: 사업비율 (사업비/보험료) (n_points,)
        combined_ratio: 합산비율 (n_points,)
        breakeven_premium: 손익분기 보험료 (n_points,)
        adequate_premium: 적정보험료 (목표이익률 반영) (n_points,)
        pv_premium_yearly: 연도별 보험료 현가 (n_points, max_year)
        pv_benefit_yearly: 연도별 급부 현가 (n_points, max_year)
        pv_expense_yearly: 연도별 사업비 현가 (n_points, max_year)
        pv_net_cf_yearly: 연도별 순CF 현가 (n_points, max_year)
        max_year: 최대 연수
    """
    profit_margin: np.ndarray
    loss_ratio: np.ndarray
    expense_ratio: np.ndarray
    combined_ratio: np.ndarray
    breakeven_premium: np.ndarray
    adequate_premium: np.ndarray
    pv_premium_yearly: Optional[np.ndarray] = None
    pv_benefit_yearly: Optional[np.ndarray] = None
    pv_expense_yearly: Optional[np.ndarray] = None
    pv_net_cf_yearly: Optional[np.ndarray] = None
    max_year: int = 0


def calc_pricing(
    result: ProjectionResult,
    target_profit_margin: float = 0.05,
) -> PricingResult:
    """가격분석을 수행한다.

    Args:
        result: 프로젝션 결과
        target_profit_margin: 목표 이익률 (기본 5%)

    Returns:
        PricingResult (총액 PV + 연도별 PV 포함)
    """
    n = result.n_points

    pv_prem = result.pv_premium
    pv_benefit = result.pv_benefit
    pv_expense = result.pv_expense

    # -- 손해율: PV(급부) / PV(보험료) --
    loss_ratio = np.where(
        pv_prem > 0,
        pv_benefit / pv_prem,
        np.inf,
    )

    # -- 사업비율: PV(사업비) / PV(보험료) --
    expense_ratio = np.where(
        pv_prem > 0,
        pv_expense / pv_prem,
        np.inf,
    )

    # -- 합산비율 --
    combined_ratio = loss_ratio + expense_ratio

    # -- 이익률: 1 - 합산비율 --
    profit_margin = np.where(
        pv_prem > 0,
        1.0 - combined_ratio,
        -np.inf,
    )

    # -- 손익분기 보험료: PV(급부+사업비) / PV(보험료납입 단위) --
    # 보험료 1원당 PV 납입액
    pv_premium_per_unit = np.where(
        result.mp.premium > 0,
        pv_prem / result.mp.premium,
        0.0,
    )

    breakeven_premium = np.where(
        pv_premium_per_unit > 0,
        (pv_benefit + pv_expense) / pv_premium_per_unit,
        0.0,
    )

    # -- 적정보험료: 손익분기 보험료 / (1 - 목표이익률) --
    adequate_premium = np.where(
        target_profit_margin < 1.0,
        breakeven_premium / (1.0 - target_profit_margin),
        breakeven_premium,
    )

    # -- 연도별 PV 산출 --
    timing = result.timing
    df = result.discount.discount_factor
    dur_years = timing.duration_years
    in_force = timing.is_in_force

    max_year = int(np.max(dur_years)) if timing.n_steps > 0 else 0

    pv_premium_yearly = calc_present_value_yearly(
        result.premium.gross_premium, df, dur_years, in_force, max_year,
    )
    pv_benefit_yearly = calc_present_value_yearly(
        result.benefit.total_benefit, df, dur_years, in_force, max_year,
    )
    pv_expense_yearly = calc_present_value_yearly(
        result.expense.total_expense, df, dur_years, in_force, max_year,
    )
    pv_net_cf_yearly = pv_premium_yearly - pv_benefit_yearly - pv_expense_yearly

    return PricingResult(
        profit_margin=profit_margin,
        loss_ratio=loss_ratio,
        expense_ratio=expense_ratio,
        combined_ratio=combined_ratio,
        breakeven_premium=breakeven_premium,
        adequate_premium=adequate_premium,
        pv_premium_yearly=pv_premium_yearly,
        pv_benefit_yearly=pv_benefit_yearly,
        pv_expense_yearly=pv_expense_yearly,
        pv_net_cf_yearly=pv_net_cf_yearly,
        max_year=max_year,
    )


def pricing_to_df(result: PricingResult, mp_ids: np.ndarray) -> pd.DataFrame:
    """Pricing 결과를 DataFrame으로 변환한다 (총액 요약)."""
    return pd.DataFrame({
        "mp_id": mp_ids,
        "profit_margin": result.profit_margin,
        "loss_ratio": result.loss_ratio,
        "expense_ratio": result.expense_ratio,
        "combined_ratio": result.combined_ratio,
        "breakeven_premium": result.breakeven_premium,
        "adequate_premium": result.adequate_premium,
    })


def pricing_yearly_pv_to_df(
    result: PricingResult,
    mp_ids: np.ndarray,
) -> pd.DataFrame:
    """연도별 PV를 long-format DataFrame으로 변환한다.

    Returns:
        DataFrame: (mp_id, year, pv_premium, pv_benefit, pv_expense, pv_net_cf)
    """
    if result.pv_premium_yearly is None or result.max_year == 0:
        return pd.DataFrame(columns=[
            "mp_id", "year", "pv_premium", "pv_benefit", "pv_expense", "pv_net_cf",
        ])

    n_points = len(mp_ids)
    years = np.arange(1, result.max_year + 1)

    # (n_points, max_year) → long format
    mp_rep = np.repeat(mp_ids, result.max_year)
    yr_rep = np.tile(years, n_points)

    return pd.DataFrame({
        "mp_id": mp_rep,
        "year": yr_rep,
        "pv_premium": result.pv_premium_yearly.ravel(),
        "pv_benefit": result.pv_benefit_yearly.ravel(),
        "pv_expense": result.pv_expense_yearly.ravel(),
        "pv_net_cf": result.pv_net_cf_yearly.ravel(),
    })
