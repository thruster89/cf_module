"""
사업비(Expense) Cash Flow 모듈

신계약비, 유지비, 수금비 등 사업비 관련 CF를 산출한다.
shape: (n_points, n_steps)
"""

from dataclasses import dataclass

import numpy as np

from cf_module.calc.decrement import DecrementResult
from cf_module.calc.timing import TimingResult
from cf_module.data.assumptions import ExpenseTable
from cf_module.data.model_point import ModelPointSet


@dataclass
class ExpenseCF:
    """사업비 Cash Flow

    Attributes:
        acquisition: 신계약비 (초년도)
        maintenance: 유지비 (매기)
        collection: 수금비 (보험료 수금 시)
        total_expense: 총 사업비
    """
    acquisition: np.ndarray
    maintenance: np.ndarray
    collection: np.ndarray
    total_expense: np.ndarray


def calc_expense_cf(
    mp: ModelPointSet,
    timing: TimingResult,
    decrement: DecrementResult,
    expense: ExpenseTable,
    acq_rate: float = 0.0,
    maint_rate: float = 0.0,
    collect_rate: float = 0.0,
) -> ExpenseCF:
    """사업비 CF를 산출한다.

    Args:
        mp: Model Point
        timing: 시간축
        decrement: 탈퇴율
        expense: 사업비율 테이블
        acq_rate: 신계약비율 (보험가입금액 대비, 기본값 사용 시)
        maint_rate: 유지비율 (보험가입금액 대비/년)
        collect_rate: 수금비율 (보험료 대비)

    Returns:
        ExpenseCF
    """
    n = mp.n_points
    s = timing.n_steps

    if s == 0:
        empty = np.zeros((n, 0), dtype=np.float64)
        return ExpenseCF(
            acquisition=empty, maintenance=empty,
            collection=empty, total_expense=empty,
        )

    sa_col = mp.sum_assured[:, np.newaxis]   # (n, 1)
    prem_col = mp.premium[:, np.newaxis]     # (n, 1)

    # -- 신계약비: t=0 시점에만 발생 (1회성) --
    acquisition = np.zeros((n, s), dtype=np.float64)
    acquisition[:, 0] = mp.sum_assured * acq_rate

    # -- 유지비: 매 시점 생존자 기준 --
    # 월별이면 연율을 12로 나눔
    maint_monthly = maint_rate / 12.0
    maintenance = decrement.tpx * sa_col * maint_monthly
    maintenance = np.where(timing.is_in_force, maintenance, 0.0)

    # -- 수금비: 보험료 납입 시점에만 발생 --
    pay_mask = timing.is_pay_period.astype(np.float64)
    collection = decrement.tpx * prem_col * collect_rate * pay_mask

    # -- 총 사업비 --
    total_expense = acquisition + maintenance + collection

    return ExpenseCF(
        acquisition=acquisition,
        maintenance=maintenance,
        collection=collection,
        total_expense=total_expense,
    )
