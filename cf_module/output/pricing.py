"""
가격산출(Pricing) 모듈

손익분석, 적정보험료 역산, 손해율 등을 산출한다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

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
    """
    profit_margin: np.ndarray
    loss_ratio: np.ndarray
    expense_ratio: np.ndarray
    combined_ratio: np.ndarray
    breakeven_premium: np.ndarray
    adequate_premium: np.ndarray


def calc_pricing(
    result: ProjectionResult,
    target_profit_margin: float = 0.05,
) -> PricingResult:
    """가격분석을 수행한다.

    Args:
        result: 프로젝션 결과
        target_profit_margin: 목표 이익률 (기본 5%)

    Returns:
        PricingResult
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

    return PricingResult(
        profit_margin=profit_margin,
        loss_ratio=loss_ratio,
        expense_ratio=expense_ratio,
        combined_ratio=combined_ratio,
        breakeven_premium=breakeven_premium,
        adequate_premium=adequate_premium,
    )


def pricing_to_df(result: PricingResult, mp_ids: np.ndarray) -> pd.DataFrame:
    """Pricing 결과를 DataFrame으로 변환한다."""
    return pd.DataFrame({
        "mp_id": mp_ids,
        "profit_margin": result.profit_margin,
        "loss_ratio": result.loss_ratio,
        "expense_ratio": result.expense_ratio,
        "combined_ratio": result.combined_ratio,
        "breakeven_premium": result.breakeven_premium,
        "adequate_premium": result.adequate_premium,
    })
