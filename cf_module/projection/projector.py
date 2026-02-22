"""
메인 프로젝션 모듈

시간축 → 탈퇴율 → CF 산출 → 할인 의 전체 파이프라인을 통합 실행한다.
단일 청크(ModelPointSet)를 입력받아 프로젝션 결과를 반환한다.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from typing import Optional

from cf_module.calc.benefit import BenefitCF, calc_benefit_cf
from cf_module.calc.decrement import DecrementResult, build_decrement
from cf_module.calc.discount import DiscountResult, build_discount, calc_present_value
from cf_module.calc.expense import ExpenseCF, calc_expense_cf
from cf_module.calc.premium import PremiumCF, calc_premium_cf
from cf_module.calc.reserve import ReserveResult, calc_reserve
from cf_module.calc.timing import TimingResult, build_timing, to_yearly
from cf_module.config import CFConfig
from cf_module.data.assumptions import AssumptionSet
from cf_module.data.model_point import ModelPointSet
from cf_module.io.reader import DataReader
from cf_module.utils.logger import get_logger

logger = get_logger("projector")


@dataclass
class ProjectionResult:
    """프로젝션 결과 (단일 청크)

    Attributes:
        mp: Model Point (입력)
        timing: 시간축
        decrement: 탈퇴율
        premium: 보험료 CF
        benefit: 급부 CF
        expense: 사업비 CF
        reserve: 준비금
        discount: 할인
        n_points: MP 건수
        n_steps: 시점 수

        -- 요약 지표 (n_points,) --
        pv_premium: 보험료 현가
        pv_benefit: 급부 현가
        pv_expense: 사업비 현가
        pv_net_cf: 순CF 현가 (보험료 - 급부 - 사업비)
    """
    mp: ModelPointSet
    timing: TimingResult
    decrement: DecrementResult
    premium: PremiumCF
    benefit: BenefitCF
    expense: ExpenseCF
    reserve: ReserveResult
    discount: DiscountResult
    n_points: int
    n_steps: int
    pv_premium: np.ndarray
    pv_benefit: np.ndarray
    pv_expense: np.ndarray
    pv_net_cf: np.ndarray


def run_projection(
    mp: ModelPointSet,
    assumptions: AssumptionSet,
    config: CFConfig,
    reader: Optional[DataReader] = None,
) -> ProjectionResult:
    """단일 청크에 대해 프로젝션을 실행한다.

    파이프라인:
    1. 시간축 생성
    2. 탈퇴율 산출
    3. 보험료 CF
    4. 급부 CF
    5. 사업비 CF
    6. 준비금
    7. 할인/현가 계산

    Args:
        mp: Model Point 데이터셋
        assumptions: 가정 데이터
        config: 전역 설정
        reader: DataReader (DB 모드에서 키 빌더 사용 시)

    Returns:
        ProjectionResult
    """
    _sep = "-" * 60
    logger.info(f"프로젝션 시작: {mp.n_points}건")
    logger.debug("")
    logger.debug("=" * 60)
    logger.debug("[PROJ] 프로젝션 파이프라인 시작: %d건, mode=%s, time_step=%s",
                 mp.n_points, config.run_mode, config.projection.time_step)
    logger.debug("=" * 60)

    # 1. 시간축 생성
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 1/8: 시간축 생성")
    logger.debug(_sep)
    timing = build_timing(mp, config.projection)

    if not config.is_monthly:
        logger.debug("[PROJ]   연별 변환 적용 (monthly -> yearly)")
        timing = to_yearly(timing)

    logger.info(f"시간축 생성 완료: {timing.n_steps}시점")

    # 2. 탈퇴율 산출
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 2/8: 탈퇴율 산출")
    logger.debug(_sep)
    decrement = build_decrement(
        mp, timing, assumptions, config.scenario,
        reader=reader, config=config,
    )

    # 3. 보험료 CF
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 3/8: 보험료 CF")
    logger.debug(_sep)
    premium = calc_premium_cf(mp, timing, decrement)
    logger.debug("[PROJ]   gross_premium shape=%s, sum=%.0f", premium.gross_premium.shape, float(np.sum(premium.gross_premium)))

    # 4. 급부 CF
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 4/8: 급부 CF")
    logger.debug(_sep)
    benefit = calc_benefit_cf(mp, timing, decrement)
    logger.debug("[PROJ]   total_benefit shape=%s, sum=%.0f", benefit.total_benefit.shape, float(np.sum(benefit.total_benefit)))

    # 5. 사업비 CF
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 5/8: 사업비 CF")
    logger.debug(_sep)
    expense = calc_expense_cf(mp, timing, decrement, assumptions.expense)
    logger.debug("[PROJ]   total_expense shape=%s, sum=%.0f", expense.total_expense.shape, float(np.sum(expense.total_expense)))

    # 6. 준비금
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 6/8: 준비금")
    logger.debug(_sep)
    reserve = calc_reserve(mp, timing, decrement, assumptions.reserve)
    logger.debug("[PROJ]   v_end shape=%s", reserve.v_end.shape)

    # 7. 할인
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 7/8: 할인")
    logger.debug(_sep)
    discount = build_discount(
        timing,
        assumptions.interest,
        rate_shock=config.scenario.interest_rate_shock,
    )
    logger.debug("[PROJ]   discount_factor shape=%s", discount.discount_factor.shape)

    # 8. 현가 계산
    logger.debug("")
    logger.debug(_sep)
    logger.debug("[PROJ] STEP 8/8: 현가 합산")
    logger.debug(_sep)
    pv_premium = calc_present_value(premium.gross_premium, discount.discount_factor)
    pv_benefit = calc_present_value(benefit.total_benefit, discount.discount_factor)
    pv_expense = calc_present_value(expense.total_expense, discount.discount_factor)
    pv_net_cf = pv_premium - pv_benefit - pv_expense

    for idx in range(min(mp.n_points, 3)):
        logger.debug(
            "[PROJ]   #%d  PV(prem)=%.0f  PV(ben)=%.0f  PV(exp)=%.0f  PV(net)=%.0f",
            idx, pv_premium[idx], pv_benefit[idx], pv_expense[idx], pv_net_cf[idx],
        )

    # debug 모드: 중간테이블 CSV 덤프
    if config.debug:
        _dump_debug_csv(
            config.output.output_dir,
            timing, decrement, premium, benefit, expense, reserve, discount,
        )

    logger.debug("")
    logger.debug("=" * 60)
    logger.info(f"프로젝션 완료: {mp.n_points}건")
    logger.debug("=" * 60)

    return ProjectionResult(
        mp=mp,
        timing=timing,
        decrement=decrement,
        premium=premium,
        benefit=benefit,
        expense=expense,
        reserve=reserve,
        discount=discount,
        n_points=mp.n_points,
        n_steps=timing.n_steps,
        pv_premium=pv_premium,
        pv_benefit=pv_benefit,
        pv_expense=pv_expense,
        pv_net_cf=pv_net_cf,
    )


def result_to_summary_df(result: ProjectionResult) -> pd.DataFrame:
    """프로젝션 결과를 요약 DataFrame으로 변환한다.

    Returns:
        MP별 요약 DataFrame (mp_id, pv_premium, pv_benefit, pv_expense, pv_net_cf)
    """
    return pd.DataFrame({
        "mp_id": result.mp.mp_ids,
        "product_cd": result.mp.product_cd,
        "age_at_entry": result.mp.age_at_entry,
        "bterm": result.mp.bterm,
        "pterm": result.mp.pterm,
        "pv_premium": result.pv_premium,
        "pv_benefit": result.pv_benefit,
        "pv_expense": result.pv_expense,
        "pv_net_cf": result.pv_net_cf,
    })


def result_to_cf_detail_df(result: ProjectionResult) -> pd.DataFrame:
    """프로젝션 결과를 시점별 CF 상세 DataFrame으로 변환한다.

    Returns:
        (mp_id, t, duration_month, age, gross_premium, death_benefit, ...) 형태의 long-format DataFrame
    """
    rows = []
    for i in range(result.n_points):
        mp_id = result.mp.mp_ids[i]
        for t in range(result.n_steps):
            if not result.timing.is_in_force[i, t]:
                continue
            rows.append({
                "mp_id": mp_id,
                "t": t,
                "duration_month": int(result.timing.duration_months[i, t]),
                "duration_year": int(result.timing.duration_years[i, t]),
                "age": int(result.timing.age[i, t]),
                "tpx": result.decrement.tpx[i, t],
                "qx_monthly": result.decrement.qx_monthly[i, t],
                "wx_monthly": result.decrement.wx_monthly[i, t],
                "gross_premium": result.premium.gross_premium[i, t],
                "death_benefit": result.benefit.death_benefit[i, t],
                "maturity_benefit": result.benefit.maturity_benefit[i, t],
                "surrender_benefit": result.benefit.surrender_benefit[i, t],
                "total_benefit": result.benefit.total_benefit[i, t],
                "total_expense": result.expense.total_expense[i, t],
                "discount_factor": result.discount.discount_factor[i, t],
                "net_cf": (
                    result.premium.gross_premium[i, t]
                    - result.benefit.total_benefit[i, t]
                    - result.expense.total_expense[i, t]
                ),
            })

    return pd.DataFrame(rows)


def _dump_debug_csv(
    output_dir: str,
    timing: TimingResult,
    decrement: DecrementResult,
    premium: PremiumCF,
    benefit: BenefitCF,
    expense: ExpenseCF,
    reserve: ReserveResult,
    discount: DiscountResult,
) -> None:
    """debug 모드: 첫 번째 MP(index=0)의 중간테이블을 CSV로 출력한다."""
    debug_dir = os.path.join(output_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    # is_in_force인 시점만 추출
    mask = timing.is_in_force[0]  # (n_steps,)

    # 공통 시점 컬럼
    common = {
        "t": timing.t[0][mask],
        "duration_months": timing.duration_months[0][mask],
        "age": timing.age[0][mask],
    }

    specs = [
        ("01_timing.csv", {
            **common,
            "elapsed_months": timing.elapsed_months[0][mask],
            "duration_years": timing.duration_years[0][mask],
            "is_pay_period": timing.is_pay_period[0][mask],
            "is_in_force": timing.is_in_force[0][mask],
        }),
        ("02_decrement.csv", {
            **common,
            "qx_annual": decrement.qx_annual[0][mask],
            "qx_monthly": decrement.qx_monthly[0][mask],
            "wx_annual": decrement.wx_annual[0][mask],
            "wx_monthly": decrement.wx_monthly[0][mask],
            "dx_monthly": decrement.dx_monthly[0][mask],
            "tpx": decrement.tpx[0][mask],
            "d_death": decrement.d_death[0][mask],
            "d_lapse": decrement.d_lapse[0][mask],
            "d_survive": decrement.d_survive[0][mask],
        }),
        ("03_premium.csv", {
            **common,
            "gross_premium": premium.gross_premium[0][mask],
            "net_premium": premium.net_premium[0][mask],
            "risk_premium": premium.risk_premium[0][mask],
            "saving_premium": premium.saving_premium[0][mask],
            "loading": premium.loading[0][mask],
        }),
        ("04_benefit.csv", {
            **common,
            "death_benefit": benefit.death_benefit[0][mask],
            "maturity_benefit": benefit.maturity_benefit[0][mask],
            "survival_benefit": benefit.survival_benefit[0][mask],
            "surrender_benefit": benefit.surrender_benefit[0][mask],
            "total_benefit": benefit.total_benefit[0][mask],
        }),
        ("05_expense.csv", {
            **common,
            "acquisition": expense.acquisition[0][mask],
            "maintenance": expense.maintenance[0][mask],
            "collection": expense.collection[0][mask],
            "total_expense": expense.total_expense[0][mask],
        }),
        ("06_reserve.csv", {
            **common,
            "v_end": reserve.v_end[0][mask],
            "deductible": reserve.deductible[0][mask],
            "amort_rate": reserve.amort_rate[0][mask],
            "w": reserve.w[0][mask],
            "surrender_value": reserve.surrender_value[0][mask],
        }),
        ("07_discount.csv", {
            **common,
            "discount_factor": discount.discount_factor[0][mask],
            "forward_rate_monthly": discount.forward_rate_monthly[0][mask],
            "spot_rate_annual": discount.spot_rate_annual[0][mask],
        }),
    ]

    for filename, columns in specs:
        df = pd.DataFrame(columns)
        df.to_csv(os.path.join(debug_dir, filename), index=False)

    # 위험률코드별 qx_annual 중간결과
    if decrement.qx_raw_by_risk is not None and decrement.rsk_rt_cd is not None:
        n_steps_masked = int(np.sum(mask))
        rsk_codes = decrement.rsk_rt_cd
        qx_raw = decrement.qx_raw_by_risk[mask]          # 원수위험률
        qx_be_ann = decrement.qx_be_annual_by_risk[mask]  # BE 연간
        qx_be_mon = decrement.qx_be_by_risk[mask]         # BE 월간

        risk_data = {**common}
        for j, cd in enumerate(rsk_codes):
            risk_data[f"raw_{cd}"] = qx_raw[:, j]
            risk_data[f"be_annual_{cd}"] = qx_be_ann[:, j]
            risk_data[f"be_monthly_{cd}"] = qx_be_mon[:, j]

        risk_data["qx_annual_total"] = decrement.qx_annual[0][mask]
        risk_data["qx_monthly_total"] = decrement.qx_monthly[0][mask]

        df_risk = pd.DataFrame(risk_data)
        df_risk.to_csv(os.path.join(debug_dir, "02a_qx_by_risk.csv"), index=False)

    logger.info(f"debug CSV 출력 완료: {debug_dir}")
