"""
단건(1 계약) end-to-end 테스트
INFRC_IDNO 1건만 로딩하여 cf_module 파이프라인을 실행하고,
기존 모듈(timing3, qx_rate_table, lapse, skew)과 결과를 비교한다.

Usage:
    python test_single_contract.py              # 기본값: 8833
    python test_single_contract.py --idno 1234  # 특정 계약
"""

import argparse
import time
import numpy as np

# ── 0. 인자 파싱 ──
parser = argparse.ArgumentParser(description="단건 계약 테스트")
parser.add_argument("--idno", type=int, default=8833, help="INFRC_IDNO (기본값: 8833)")
args = parser.parse_args()

# ── 0-1. DEBUG 모드 활성화 ──
from cf_module.utils.logger import enable_debug
enable_debug()

# ── 1. cf_module 파이프라인 실행 ──

from cf_module.config import CFConfig, DBConfig, RunsetParams, ProjectionConfig, BatchConfig, ScenarioConfig, OutputConfig
from cf_module.io.reader import DataReader
from cf_module.data.model_point import load_model_points
from cf_module.data.assumptions import AssumptionLoader
from cf_module.projection.projector import run_projection, result_to_summary_df

DB_PATH = r"C:\Users\thrus\Downloads\VSOLN2\VSOLN2.vdb"

config = CFConfig(
    db=DBConfig(db_type="sqlite", path=DB_PATH),
    runset=RunsetParams(infrc_seq=1, infrc_idno=args.idno, clos_ym="202309", assm_ym="202306"),
    projection=ProjectionConfig(time_step="monthly", base_date="202309"),
    batch=BatchConfig(chunk_size=100_000),
    scenario=ScenarioConfig(),
    output=OutputConfig(output_dir="./output"),
    run_targets=["ifrs17"],
    debug=True,
)

print("=" * 60)
print(f"cf_module 단건 테스트: INFRC_IDNO={args.idno}")
print("=" * 60)

# Reader 생성 + 쿼리 로딩
reader = DataReader(config.db)
reader.load_queries(config.queries_path)

# ── MP 로딩: DB에서 1건만 조회 (II_INFRC_SINGLE) ──
t0 = time.time()
print("\n[1] MP 로딩 중...")

mp = load_model_points(
    reader, config,
    query_name="II_INFRC_SINGLE",
    params=config.runset.query_params_single,
)
print(f"    로딩 완료: {mp.n_points}건 ({time.time()-t0:.1f}s)")

print(f"\n[MP 정보]")
print(f"  mp_id       : {mp.mp_ids}")
print(f"  product_cd  : {mp.product_cd}")
print(f"  sex_cd      : {mp.sex_cd}")
print(f"  age_at_entry: {mp.age_at_entry}")
print(f"  bterm       : {mp.bterm}")
print(f"  pterm       : {mp.pterm}")
print(f"  premium     : {mp.premium}")
print(f"  sum_assured : {mp.sum_assured}")

# ── 가정 로딩 ──
print("\n[2] 가정 데이터 로딩 중...")
t1 = time.time()
loader = AssumptionLoader(reader, config)
assumptions = loader.load_all(
    params=config.runset.query_params_with_assm,
    mp_ids=mp.mp_ids,
    mp=mp,
)
print(f"    로딩 완료 ({time.time()-t1:.1f}s)")
print(f"  mortality: rsk_rt_cd={assumptions.mortality.rsk_rt_cd}")
print(f"  mortality: chr_cd={assumptions.mortality.chr_cd}")
print(f"  mortality: mm_trf={assumptions.mortality.mm_trf_way_cd}")
print(f"  mortality: raw_val shape={assumptions.mortality.raw_val.shape if assumptions.mortality.raw_val is not None else None}")
print(f"  lapse: raw_data shape={assumptions.lapse.raw_data.shape if assumptions.lapse.raw_data is not None else None}")
print(f"  skew: raw_data shape={assumptions.skew.raw_data.shape if assumptions.skew.raw_data is not None else None}")
print(f"  beprd: raw_data shape={assumptions.beprd_raw_data.shape if assumptions.beprd_raw_data is not None else None}")

# ── 프로젝션 실행 ──
print("\n[3] 프로젝션 실행 중...")
t2 = time.time()
result = run_projection(mp, assumptions, config, reader=reader)
print(f"    프로젝션 완료 ({time.time()-t2:.1f}s)")

# ── 결과 요약 ──
print("\n" + "=" * 60)
print("cf_module 결과 요약")
print("=" * 60)

dec = result.decrement
print(f"\n[사망률 qx_monthly]")
print(f"  shape: {dec.qx_monthly.shape}")
print(f"  처음 12개월: {dec.qx_monthly[0, :12]}")
print(f"  sum: {np.sum(dec.qx_monthly[0, :]):.8f}")

if dec.qx_be_by_risk is not None:
    print(f"\n[위험률코드별 qx_be_by_risk]")
    print(f"  shape: {dec.qx_be_by_risk.shape}")
    print(f"  rsk_rt_cd: {dec.rsk_rt_cd}")
    for j in range(min(5, dec.qx_be_by_risk.shape[1])):
        vals = dec.qx_be_by_risk[:12, j]
        print(f"  risk[{j}] 처음 12개월: {vals}")

print(f"\n[해약률 wx_monthly]")
print(f"  shape: {dec.wx_monthly.shape}")
print(f"  처음 12개월: {dec.wx_monthly[0, :12]}")

if dec.skew is not None:
    print(f"\n[스큐]")
    print(f"  shape: {dec.skew.shape}")
    print(f"  처음 24개월: {dec.skew[:24]}")

print(f"\n[생존확률 tpx]")
print(f"  처음 12개월: {dec.tpx[0, :12]}")

# 타이밍 정보
timing = result.timing
print(f"\n[타이밍]")
print(f"  n_steps: {timing.n_steps}")
print(f"  duration_years[0,:12]: {timing.duration_years[0, :12]}")
print(f"  duration_months[0,:12]: {timing.duration_months[0, :12]}")
print(f"  age[0,:12]: {timing.age[0, :12]}")

# 요약 DF
summary = result_to_summary_df(result)
print(f"\n[요약 DF]")
print(summary)

print(f"\n총 소요시간: {time.time()-t0:.1f}s")
print("=" * 60)
