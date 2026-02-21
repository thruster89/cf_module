"""
통합 데이터 리더

SQLite3(레거시), DuckDB(신규), CSV 등 다양한 소스에서 데이터를 읽어
pandas DataFrame 또는 numpy dict로 반환한다.
queries.json 기반 SQL 쿼리 실행을 지원한다.

성능 최적화:
- 커넥션 캐싱: 동일 DB에 대해 커넥션을 재사용한다.
- DuckDB 네이티브: 컬럼 기반 실행, 병렬 스캔, 서브쿼리 최적화
- DuckDB fetchnumpy(): pandas를 거치지 않고 numpy 배열로 직접 반환
- 청크 읽기: 대량 테이블을 LIMIT/OFFSET으로 분할 로딩한다.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from cf_module.config import DBConfig


class DataReader:
    """통합 데이터 리더

    커넥션을 캐싱하여 반복 쿼리 시 오버헤드를 제거한다.
    context manager 또는 close()로 종료한다.

    사용 예:
        with DataReader(db_config) as reader:
            reader.load_queries("queries.json")
            df = reader.fetch_data("II_INFRC", params)
    """

    def __init__(self, db_config: DBConfig):
        self.db_config = db_config
        self._queries: dict = {}
        self._conn = None

    # -- context manager --

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self) -> None:
        """캐싱된 커넥션을 종료한다."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- connection management --

    def _get_conn_sqlite(self):
        """SQLite 커넥션을 반환한다 (캐싱)."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_config.path)
        return self._conn

    def _get_conn_duckdb(self):
        """DuckDB 네이티브 커넥션을 반환한다 (캐싱)."""
        if self._conn is not None:
            return self._conn

        try:
            import duckdb
        except ImportError:
            raise ImportError("DuckDB를 사용하려면 `pip install duckdb`를 실행하세요.")

        db_path = self.db_config.path
        if db_path:
            self._conn = duckdb.connect(db_path)
        else:
            self._conn = duckdb.connect()

        return self._conn

    # -- query loading --

    def load_queries(self, queries_path: str) -> dict:
        """queries.json에서 SQL 쿼리 정의를 로드한다."""
        path = Path(queries_path)
        if not path.exists():
            raise FileNotFoundError(f"쿼리 파일을 찾을 수 없습니다: {queries_path}")
        with open(path, "r", encoding="utf-8") as f:
            self._queries = json.load(f)
        return self._queries

    # -- query execution --

    def execute_query(
        self,
        query: str,
        params: tuple = (),
    ) -> pd.DataFrame:
        """SQL 쿼리를 실행하고 DataFrame을 반환한다."""
        db_type = self.db_config.db_type

        if db_type == "sqlite":
            return self._execute_sqlite(query, params)
        elif db_type == "duckdb":
            return self._execute_duckdb(query, params)
        else:
            raise ValueError(f"지원하지 않는 DB 타입: {db_type}")

    def fetch_data(
        self,
        query_name: str,
        params: tuple = (),
    ) -> Optional[pd.DataFrame]:
        """쿼리 이름으로 데이터를 조회한다."""
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        return self.execute_query(sql, params)

    def fetch_chunk(
        self,
        query_name: str,
        params: tuple = (),
        limit: int = 10_000,
        offset: int = 0,
    ) -> pd.DataFrame:
        """쿼리 결과를 청크 단위로 조회한다.

        대량 테이블 로딩 시 메모리를 절약한다.

        Args:
            query_name: 쿼리 이름
            params: 쿼리 파라미터
            limit: 최대 행 수
            offset: 시작 위치

        Returns:
            DataFrame (최대 limit 행)
        """
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        sql = f"SELECT * FROM ({sql}) _chunk LIMIT {limit} OFFSET {offset}"
        return self.execute_query(sql, params)

    def fetch_count(
        self,
        query_name: str,
        params: tuple = (),
    ) -> int:
        """쿼리 결과 건수를 조회한다."""
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        count_sql = f"SELECT COUNT(*) as cnt FROM ({sql}) _cnt"
        df = self.execute_query(count_sql, params)
        return int(df["cnt"].iloc[0])

    # -- numpy direct access (DuckDB 전용, pandas 우회) --

    def fetch_numpy(
        self,
        query_name: str,
        params: tuple = (),
    ) -> Dict[str, np.ndarray]:
        """쿼리 결과를 numpy dict로 직접 반환한다 (DuckDB 전용).

        DuckDB의 fetchnumpy()를 사용하여 pandas DataFrame 변환 없이
        {컬럼명: ndarray} 형태로 바로 반환한다.

        SQLite에서는 fallback으로 DataFrame을 거쳐 변환한다.

        Returns:
            {column_name: np.ndarray} dict
        """
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        if self.db_config.db_type == "duckdb":
            conn = self._get_conn_duckdb()
            result = conn.execute(sql, list(params))
            return result.fetchnumpy()
        else:
            # SQLite fallback: DataFrame 경유
            df = self.execute_query(sql, params)
            return {col: df[col].to_numpy() for col in df.columns}

    def fetch_arrow(
        self,
        query_name: str,
        params: tuple = (),
    ):
        """쿼리 결과를 PyArrow Table로 반환한다 (DuckDB 전용).

        zero-copy numpy 변환이 필요할 때 사용한다.
        SQLite에서는 지원하지 않는다.

        Returns:
            pyarrow.Table
        """
        if self.db_config.db_type != "duckdb":
            raise NotImplementedError(
                "Arrow 반환은 DuckDB에서만 지원합니다."
            )

        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        conn = self._get_conn_duckdb()
        result = conn.execute(sql, list(params))
        return result.arrow()

    # -- file readers --

    def read_csv(
        self,
        file_path: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """CSV 파일을 읽어 DataFrame을 반환한다."""
        return pd.read_csv(file_path, **kwargs)

    def read_excel(
        self,
        file_path: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Excel 파일을 읽어 DataFrame을 반환한다."""
        return pd.read_excel(file_path, **kwargs)

    # -- private methods --

    def _execute_sqlite(self, query: str, params: tuple) -> pd.DataFrame:
        """SQLite3 쿼리 실행 (커넥션 캐싱)"""
        conn = self._get_conn_sqlite()
        return pd.read_sql_query(query, conn, params=params)

    def _execute_duckdb(self, query: str, params: tuple) -> pd.DataFrame:
        """DuckDB 네이티브 쿼리 실행 (커넥션 캐싱)

        fetchnumpy() → pd.DataFrame(): pandas 블록 통합(consolidation) 생략으로
        wide 테이블(60+ 컬럼) 로딩 성능이 향상된다.
        """
        conn = self._get_conn_duckdb()
        result = conn.execute(query, list(params))
        return pd.DataFrame(result.fetchnumpy())
