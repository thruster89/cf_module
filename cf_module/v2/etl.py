"""
ETL: Legacy DB(VSOLN2.vdb) → v2 DuckDB 스키마 변환

사용법:
    from cf_module.v2.etl import migrate_legacy_db
    migrate_legacy_db("legacy.vdb", "v2.duckdb")

변환 핵심:
1. flat 테이블 → 정규화 star schema
2. 복합키 18개 필드 → assm_profile 사전계산
3. 3개 테이블 JOIN → map_contract_risk에 exit 플래그 통합
4. 문자열 rate dict → fact_mortality/lapse/skew에 행 단위 저장
"""

import sqlite3
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from cf_module.v2.schema import create_schema


def migrate_legacy_db(
    legacy_path: str,
    v2_path: str,
    infrc_seq: int = 1,
    assm_ym: str = "202306",
    assm_grp_id: str = "AGR06328",
    idno_start: Optional[int] = None,
    idno_end: Optional[int] = None,
) -> duckdb.DuckDBPyConnection:
    """Legacy SQLite DB를 v2 DuckDB로 변환한다.

    Args:
        legacy_path: 원본 VSOLN2.vdb 경로
        v2_path: 출력 v2 DuckDB 경로
        infrc_seq: 계약 구분자 (기본 1)
        assm_ym: 가정년월
        assm_grp_id: 가정 그룹 ID
        idno_start: 계약 ID 범위 시작 (None=전체)
        idno_end: 계약 ID 범위 끝 (None=전체)

    Returns:
        v2 DuckDB 커넥션
    """
    # 1. v2 스키마 생성
    v2 = create_schema(v2_path)

    # 2. Legacy DB를 DuckDB에 attach
    v2.execute(f"ATTACH '{legacy_path}' AS legacy (TYPE sqlite, READ_ONLY)")

    # 3. 단계별 마이그레이션
    _migrate_products(v2)
    _migrate_risks(v2, infrc_seq, idno_start, idno_end, assm_ym)
    _migrate_contracts(v2, infrc_seq, idno_start, idno_end, assm_grp_id)
    _migrate_contract_risk_map(v2, infrc_seq, idno_start, idno_end)
    _migrate_mortality_rates(v2, infrc_seq, idno_start, idno_end)
    _migrate_lapse_rates(v2)
    _migrate_skew_rates(v2)
    _migrate_beprd_rates(v2)
    _migrate_reserves(v2, infrc_seq, idno_start, idno_end)
    _update_profile_counts(v2)

    v2.execute("DETACH legacy")
    return v2


def _migrate_products(v2: duckdb.DuckDBPyConnection):
    """상품 차원 테이블 생성."""
    v2.execute("""
        INSERT OR IGNORE INTO dim_product (prod_cd, prod_grp, cls_cd, cov_cd)
        SELECT DISTINCT
            PROD_CD,
            COALESCE(PROD_CD, ''),
            CLS_CD,
            COV_CD
        FROM legacy.II_INFRC
    """)


def _migrate_risks(
    v2: duckdb.DuckDBPyConnection,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
    assm_ym: str,
):
    """위험률 차원 테이블: IR_RSKRT_CHR + IP_R_RSKRT_C 통합."""
    where_clause = _build_idno_where("i", infrc_seq, idno_start, idno_end)

    v2.execute(f"""
        INSERT OR IGNORE INTO dim_risk (
            risk_cd, risk_name, chr_cd, is_death, risk_group,
            mm_trf_way_cd, revi_ym
        )
        SELECT DISTINCT
            chr.RSK_RT_CD,
            chr.RSK_RT_NM,
            chr.RSK_RT_CHR_CD,
            CASE WHEN CAST(chr.DEAD_RT_DVCD AS VARCHAR) = '0' THEN true ELSE false END,
            COALESCE(CAST(grp.RSK_GRP_NO AS VARCHAR), '0'),
            COALESCE(CAST(chr.MM_TRF_WAY_CD AS INTEGER), 1),
            chr.REVI_YM
        FROM legacy.IR_RSKRT_CHR chr
        LEFT JOIN (
            SELECT DISTINCT RSK_RT_CD, RSK_GRP_NO
            FROM legacy.IP_R_RSKRT_C
            WHERE INFRC_SEQ = {infrc_seq}
        ) grp ON chr.RSK_RT_CD = grp.RSK_RT_CD
        WHERE chr.RSK_RT_CD IN (
            SELECT DISTINCT RSK_RT_CD
            FROM legacy.IP_R_RSKRT_C
            WHERE INFRC_SEQ = {infrc_seq}
        )
    """)


def _migrate_contracts(
    v2: duckdb.DuckDBPyConnection,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
    assm_grp_id: str,
):
    """계약 마스터 + assm_profile 사전계산."""
    where_clause = _build_idno_where("i", infrc_seq, idno_start, idno_end)

    # 먼저 원본 데이터를 DataFrame으로 읽기
    df = v2.execute(f"""
        SELECT
            i.INFRC_IDNO AS contract_id,
            i.PROD_CD AS prod_cd,
            COALESCE(i.PROD_CD, '') AS prod_grp,
            COALESCE(i.SEX_CD, '') AS sex,
            COALESCE(CAST(i.ISRD_JOIN_AGE AS INTEGER), 0) AS entry_age,
            i.CTR_YM AS ctr_ym,
            COALESCE(CAST(i.INSTRM_YYCNT AS INTEGER), 0) AS bterm,
            COALESCE(CAST(i.PAYPR_YYCNT AS INTEGER), 0) AS pterm,
            COALESCE(CAST(i.PREM AS DOUBLE), 0) AS premium,
            COALESCE(CAST(i.INSAMT AS DOUBLE), 0) AS sum_assured,
            COALESCE(i.CLS_CD, '') AS cls_cd,
            COALESCE(i.COV_CD, '') AS cov_cd,
            COALESCE(i.ASSM_DIV_VAL1, '') AS assm_div_val1,
            COALESCE(i.ASSM_DIV_VAL2, '') AS assm_div_val2,
            COALESCE(i.ASSM_DIV_VAL3, '') AS assm_div_val3,
            COALESCE(i.ASSM_DIV_VAL4, '') AS assm_div_val4,
            COALESCE(i.ASSM_DIV_VAL5, '') AS assm_div_val5,
            COALESCE(i.ASSM_DIV_VAL6, '') AS assm_div_val6,
            COALESCE(i.ASSM_DIV_VAL7, '') AS assm_div_val7,
            COALESCE(i.ASSM_DIV_VAL8, '') AS assm_div_val8,
            COALESCE(i.ASSM_DIV_VAL9, '') AS assm_div_val9,
            COALESCE(i.ASSM_DIV_VAL10, '') AS assm_div_val10,
            COALESCE(i.ASSM_DIV_VAL11, '') AS assm_div_val11,
            COALESCE(i.ASSM_DIV_VAL12, '') AS assm_div_val12,
            COALESCE(i.ASSM_DIV_VAL13, '') AS assm_div_val13,
            COALESCE(i.ASSM_DIV_VAL14, '') AS assm_div_val14,
            COALESCE(i.ASSM_DIV_VAL15, '') AS assm_div_val15
        FROM legacy.II_INFRC i
        WHERE {where_clause}
    """).fetchdf()

    if df.empty:
        return

    # assm_profile 계산: prod_grp + 가정에 영향을 주는 차원들의 조합
    # 같은 프로파일 = 같은 위험률/해지율/스큐 테이블
    profile_cols = ["prod_grp", "sex", "cls_cd", "cov_cd"]
    df["assm_profile"] = df[profile_cols].apply(
        lambda row: "|".join(str(v) for v in row), axis=1
    )

    v2.execute("INSERT INTO dim_contract SELECT * FROM df")

    # 프로파일 메타 등록
    profiles = df.groupby("assm_profile").agg(
        prod_grp=("prod_grp", "first"),
        n_contracts=("contract_id", "count"),
    ).reset_index()
    profiles["description"] = profiles.apply(
        lambda r: f"{r['prod_grp']} ({r['n_contracts']}건)", axis=1
    )

    v2.execute("""
        INSERT OR IGNORE INTO meta_assm_profile (assm_profile, prod_grp, description, n_contracts)
        SELECT assm_profile, prod_grp, description, n_contracts FROM profiles
    """)


def _migrate_contract_risk_map(
    v2: duckdb.DuckDBPyConnection,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
):
    """계약-위험률 매핑: 3개 테이블을 1개로 통합."""
    where_clause = _build_idno_where("cov", infrc_seq, idno_start, idno_end)

    v2.execute(f"""
        INSERT OR IGNORE INTO map_contract_risk (
            contract_id, risk_cd, is_exit_rsv, is_exit_bnft, is_exit_pay, is_bnft_risk
        )
        SELECT
            cov.INFRC_IDNO,
            cov.RSK_RT_CD,
            COALESCE(cov.RSVAMT_DEFRY_DRPO_RSKRT_YN = 'Y', false),
            COALESCE(bnft.BNFT_DRPO_RSKRT_YN = 'Y', false),
            COALESCE(cov.PYEXSP_DRPO_RSKRT_YN = 'Y', false),
            COALESCE(bnft.BNFT_RSKRT_YN = 'Y', false)
        FROM legacy.IP_R_COV_RSKRT_C cov
        LEFT JOIN legacy.IP_R_BNFT_RSKRT_C bnft
            ON cov.INFRC_IDNO = bnft.INFRC_IDNO
            AND cov.RSK_RT_CD = bnft.RSK_RT_CD
            AND cov.INFRC_SEQ = bnft.INFRC_SEQ
        WHERE {where_clause}
    """)


def _migrate_mortality_rates(
    v2: duckdb.DuckDBPyConnection,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
):
    """위험률 값: IR_RSKRT_VAL → fact_mortality (risk_cd, age, rate)."""
    v2.execute(f"""
        INSERT OR IGNORE INTO fact_mortality (risk_cd, age, rate)
        SELECT
            val.RSK_RT_CD,
            CASE
                WHEN chr.RSK_RT_CHR_CD = 'S' THEN -1
                ELSE COALESCE(CAST(val.AGE AS SMALLINT), -1)
            END,
            CAST(val.RSK_RT AS DOUBLE)
        FROM legacy.IR_RSKRT_VAL val
        JOIN legacy.IR_RSKRT_CHR chr
            ON val.RSK_RT_CD = chr.RSK_RT_CD
            AND val.REVI_YM = chr.REVI_YM
        WHERE val.RSK_RT_CD IN (
            SELECT DISTINCT RSK_RT_CD
            FROM legacy.IP_R_RSKRT_C
            WHERE INFRC_SEQ = {infrc_seq}
        )
    """)


def _migrate_lapse_rates(v2: duckdb.DuckDBPyConnection):
    """해지율: IA_T_TRMNAT_RT → fact_lapse.

    현재 flat 구조(18키 + N값)를 읽어서, assm_profile별로 정규화.
    이 함수는 전체 해지율 테이블을 읽고, 값 컬럼을 경과월 행으로 unpivot.
    """
    try:
        df = v2.execute("SELECT * FROM legacy.IA_T_TRMNAT_RT").fetchdf()
    except Exception:
        return

    if df.empty:
        return

    cols = df.columns.tolist()
    # 키 컬럼: 처음 18개, 값 컬럼: 20번째 이후 (19번째는 구분자 등)
    n_key_cols = min(18, len(cols))
    val_start = 20 if len(cols) > 20 else n_key_cols

    # assm_profile 생성 (키 컬럼 중 주요 차원만 사용)
    key_df = df.iloc[:, :n_key_cols].fillna("").astype(str)

    # 값 컬럼을 경과월로 변환
    val_df = df.iloc[:, val_start:].apply(pd.to_numeric, errors="coerce").fillna(0)

    rows = []
    for i in range(len(df)):
        # assm_profile = 키 컬럼 concatenation
        profile = "|".join(key_df.iloc[i, :3].values)  # FILE_ID|PROD|ETC1

        # pay_phase: 마지막 키 컬럼이 PAY_TYPE
        pay_type = str(key_df.iloc[i, n_key_cols - 1]).strip()
        pay_phase = "paying" if pay_type == "1" else "paidup"

        for dur_idx, rate in enumerate(val_df.iloc[i].values):
            if rate != 0:
                rows.append({
                    "assm_profile": profile,
                    "pay_phase": pay_phase,
                    "duration": dur_idx + 1,
                    "rate": float(rate),
                })

    if rows:
        lapse_df = pd.DataFrame(rows)
        v2.execute("INSERT INTO fact_lapse SELECT * FROM lapse_df")


def _migrate_skew_rates(v2: duckdb.DuckDBPyConnection):
    """스큐: IA_T_SKEW → fact_skew."""
    try:
        df = v2.execute("SELECT * FROM legacy.IA_T_SKEW").fetchdf()
    except Exception:
        return

    if df.empty:
        return

    cols = df.columns.tolist()
    n_key_cols = min(17, len(cols))
    val_start = n_key_cols

    key_df = df.iloc[:, :n_key_cols].fillna("").astype(str)
    val_df = df.iloc[:, val_start:].apply(pd.to_numeric, errors="coerce").fillna(1.0)

    rows = []
    for i in range(len(df)):
        profile = "|".join(key_df.iloc[i, :3].values)
        for dur_idx, factor in enumerate(val_df.iloc[i].values):
            rows.append({
                "assm_profile": profile,
                "duration": dur_idx + 1,
                "factor": float(factor),
            })

    if rows:
        skew_df = pd.DataFrame(rows)
        v2.execute("INSERT INTO fact_skew SELECT * FROM skew_df")


def _migrate_beprd_rates(v2: duckdb.DuckDBPyConnection):
    """BEPRD: IA_R_BEPRD_DEFRY_RT → fact_beprd."""
    try:
        df = v2.execute("SELECT * FROM legacy.IA_R_BEPRD_DEFRY_RT").fetchdf()
    except Exception:
        return

    if df.empty:
        return

    cols = df.columns.tolist()
    n_key_cols = min(18, len(cols))
    val_start = n_key_cols

    key_df = df.iloc[:, :n_key_cols].fillna("").astype(str)
    val_df = df.iloc[:, val_start:].apply(pd.to_numeric, errors="coerce").fillna(1.0)

    rows = []
    for i in range(len(df)):
        profile = "|".join(key_df.iloc[i, :2].values)  # FILE_ID|RSK
        risk_cd = str(key_df.iloc[i, 1]).strip()
        for dur_idx, rate in enumerate(val_df.iloc[i].values):
            rows.append({
                "assm_profile": profile,
                "risk_cd": risk_cd,
                "duration": dur_idx + 1,
                "rate": float(rate),
            })

    if rows:
        beprd_df = pd.DataFrame(rows)
        v2.execute("INSERT INTO fact_beprd SELECT * FROM beprd_df")


def _migrate_reserves(
    v2: duckdb.DuckDBPyConnection,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
):
    """준비금: II_RSVAMT_BAS → fact_reserve."""
    where_clause = _build_idno_where("r", infrc_seq, idno_start, idno_end)

    try:
        df = v2.execute(f"""
            SELECT * FROM legacy.II_RSVAMT_BAS r
            WHERE {where_clause}
        """).fetchdf()
    except Exception:
        return

    if df.empty:
        return

    # vend_rsvamt1 ~ vend_rsvamt120 같은 컬럼을 unpivot
    id_col = None
    for c in df.columns:
        if "IDNO" in c.upper():
            id_col = c
            break

    if id_col is None:
        return

    rsvamt_cols = [c for c in df.columns if "RSVAMT" in c.upper() and c != id_col]
    rows = []
    for _, row in df.iterrows():
        contract_id = int(row[id_col])
        for yr_idx, col in enumerate(rsvamt_cols):
            val = row[col]
            if pd.notna(val) and val != 0:
                rows.append({
                    "contract_id": contract_id,
                    "duration_year": yr_idx + 1,
                    "reserve_amt": float(val),
                })

    if rows:
        reserve_df = pd.DataFrame(rows)
        v2.execute("INSERT INTO fact_reserve SELECT * FROM reserve_df")


def _update_profile_counts(v2: duckdb.DuckDBPyConnection):
    """프로파일별 계약 수 갱신."""
    v2.execute("""
        UPDATE meta_assm_profile
        SET n_contracts = (
            SELECT COUNT(*)
            FROM dim_contract c
            WHERE c.assm_profile = meta_assm_profile.assm_profile
        )
    """)


def _build_idno_where(
    alias: str,
    infrc_seq: int,
    idno_start: Optional[int],
    idno_end: Optional[int],
) -> str:
    """INFRC_IDNO 범위 WHERE 절 생성."""
    parts = [f"{alias}.INFRC_SEQ = {infrc_seq}"]
    if idno_start is not None:
        parts.append(f"{alias}.INFRC_IDNO >= {idno_start}")
    if idno_end is not None:
        parts.append(f"{alias}.INFRC_IDNO <= {idno_end}")
    return " AND ".join(parts) if parts else "1=1"
