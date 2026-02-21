"""
통합 데이터 리더

SQLite3, DuckDB, CSV 등 다양한 소스에서 데이터를 읽어 pandas DataFrame으로 반환한다.
queries.json 기반 SQL 쿼리 실행을 지원한다.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from cf_module.config import DBConfig


class DataReader:
    """통합 데이터 리더"""

    def __init__(self, db_config: DBConfig):
        self.db_config = db_config
        self._queries: dict = {}

    def load_queries(self, queries_path: str) -> dict:
        """queries.json에서 SQL 쿼리 정의를 로드한다."""
        path = Path(queries_path)
        if not path.exists():
            raise FileNotFoundError(f"쿼리 파일을 찾을 수 없습니다: {queries_path}")
        with open(path, "r", encoding="utf-8") as f:
            self._queries = json.load(f)
        return self._queries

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
        """쿼리 이름으로 데이터를 조회한다. (기존 query_manager.fetch_data 역할)"""
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")

        return self.execute_query(sql, params)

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
        """SQLite3 쿼리 실행"""
        with sqlite3.connect(self.db_config.path) as conn:
            return pd.read_sql_query(query, conn, params=params)

    def _execute_duckdb(self, query: str, params: tuple) -> pd.DataFrame:
        """DuckDB 쿼리 실행"""
        try:
            import duckdb
        except ImportError:
            raise ImportError("DuckDB를 사용하려면 `pip install duckdb`를 실행하세요.")

        con = duckdb.connect(self.db_config.path)
        try:
            result = con.execute(query, list(params))
            return result.fetchdf()
        finally:
            con.close()
