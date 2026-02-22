"""
통합 데이터 리더

SQLite3(레거시), DuckDB(신규), CSV 등 다양한 소스에서 데이터를 읽어
pandas DataFrame 또는 numpy dict로 반환한다.
queries/ 디렉터리의 개별 .sql 파일에서 쿼리를 로딩한다.

성능 최적화:
- 커넥션 캐싱: 동일 DB에 대해 커넥션을 재사용한다.
- DuckDB 네이티브: 컬럼 기반 실행, 병렬 스캔, 서브쿼리 최적화
- DuckDB fetchnumpy(): pandas를 거치지 않고 numpy 배열로 직접 반환
- 청크 읽기: 대량 테이블을 LIMIT/OFFSET으로 분할 로딩한다.
"""

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from cf_module.config import DBConfig

# named parameter 패턴: :param_name
_NAMED_PARAM_RE = re.compile(r":([A-Za-z_]\w*)")


class DataReader:
    """통합 데이터 리더

    커넥션을 캐싱하여 반복 쿼리 시 오버헤드를 제거한다.
    context manager 또는 close()로 종료한다.

    사용 예:
        with DataReader(db_config) as reader:
            reader.load_queries("queries/")
            df = reader.fetch_data("II_INFRC", {"infrc_seq": 1, "idno_start": 100, "idno_end": 200})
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
        """쿼리를 로딩한다.

        queries_path가 디렉터리이면 내부 .sql 파일을 개별 로딩하고,
        파일(JSON)이면 레거시 호환으로 로딩한다.
        """
        path = Path(queries_path)

        if path.is_dir():
            return self._load_queries_from_dir(path)
        elif path.is_file() and path.suffix == ".json":
            return self._load_queries_from_json(path)
        else:
            raise FileNotFoundError(f"쿼리 경로를 찾을 수 없습니다: {queries_path}")

    def _load_queries_from_dir(self, dir_path: Path) -> dict:
        """queries/ 디렉터리에서 .sql 파일을 로딩한다."""
        self._queries = {}
        for sql_file in sorted(dir_path.glob("*.sql")):
            query_name = sql_file.stem
            sql = sql_file.read_text(encoding="utf-8").strip()
            self._queries[query_name] = {"query": sql}
        return self._queries

    def _load_queries_from_json(self, json_path: Path) -> dict:
        """레거시: queries.json에서 SQL 쿼리를 로딩한다."""
        import json
        with open(json_path, "r", encoding="utf-8") as f:
            self._queries = json.load(f)
        return self._queries

    # -- named parameter conversion --

    def _convert_named_params(
        self, sql: str, params: dict,
    ) -> tuple:
        """named parameter(:name)를 DB 엔진에 맞게 변환한다.

        SQLite: :name → :name (그대로), dict 전달
        DuckDB: :name → $idx (위치 기반), list 전달

        Returns:
            (converted_sql, converted_params)
        """
        if not params:
            return sql, {} if self.db_config.db_type == "sqlite" else []

        db_type = self.db_config.db_type

        if db_type == "sqlite":
            return sql, params

        # DuckDB: :name → $N (위치 기반, 동일 이름은 같은 인덱스 재사용)
        seen = {}
        param_list = []

        def replacer(match):
            name = match.group(1)
            if name not in params:
                return match.group(0)
            if name not in seen:
                param_list.append(params[name])
                seen[name] = len(param_list)
            return f"${seen[name]}"

        converted_sql = _NAMED_PARAM_RE.sub(replacer, sql)
        return converted_sql, param_list

    # -- query resolution --

    def _resolve_query(self, query_name: str) -> str:
        """쿼리 이름으로 SQL 문자열을 가져온다."""
        query_def = self._queries.get(query_name)
        if not query_def:
            raise KeyError(f"쿼리를 찾을 수 없습니다: {query_name}")

        sql = query_def.get("query", "")
        if not sql:
            raise ValueError(f"쿼리 SQL이 비어 있습니다: {query_name}")
        return sql

    # -- query execution --

    def execute_query(
        self,
        query: str,
        params: Union[dict, tuple] = (),
    ) -> pd.DataFrame:
        """SQL 쿼리를 실행하고 DataFrame을 반환한다."""
        if isinstance(params, dict):
            query, params = self._convert_named_params(query, params)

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
        params: Union[dict, tuple] = (),
    ) -> Optional[pd.DataFrame]:
        """쿼리 이름으로 데이터를 조회한다."""
        sql = self._resolve_query(query_name)
        return self.execute_query(sql, params)

    def fetch_chunk(
        self,
        query_name: str,
        params: Union[dict, tuple] = (),
        limit: int = 10_000,
        offset: int = 0,
    ) -> pd.DataFrame:
        """쿼리 결과를 청크 단위로 조회한다."""
        sql = self._resolve_query(query_name)
        sql = f"SELECT * FROM ({sql}) _chunk LIMIT {limit} OFFSET {offset}"
        return self.execute_query(sql, params)

    def fetch_count(
        self,
        query_name: str,
        params: Union[dict, tuple] = (),
    ) -> int:
        """쿼리 결과 건수를 조회한다."""
        sql = self._resolve_query(query_name)
        count_sql = f"SELECT COUNT(*) as cnt FROM ({sql}) _cnt"
        df = self.execute_query(count_sql, params)
        return int(df["cnt"].iloc[0])

    # -- numpy direct access (DuckDB 전용, pandas 우회) --

    def fetch_numpy(
        self,
        query_name: str,
        params: Union[dict, tuple] = (),
    ) -> Dict[str, np.ndarray]:
        """쿼리 결과를 numpy dict로 직접 반환한다 (DuckDB 전용).

        DuckDB의 fetchnumpy()를 사용하여 pandas DataFrame 변환 없이
        {컬럼명: ndarray} 형태로 바로 반환한다.

        SQLite에서는 fallback으로 DataFrame을 거쳐 변환한다.
        """
        sql = self._resolve_query(query_name)

        if isinstance(params, dict):
            sql, params = self._convert_named_params(sql, params)

        if self.db_config.db_type == "duckdb":
            conn = self._get_conn_duckdb()
            result = conn.execute(sql, list(params) if isinstance(params, tuple) else params)
            return result.fetchnumpy()
        else:
            df = self._execute_sqlite(sql, params)
            return {col: df[col].to_numpy() for col in df.columns}

    def fetch_arrow(
        self,
        query_name: str,
        params: Union[dict, tuple] = (),
    ):
        """쿼리 결과를 PyArrow Table로 반환한다 (DuckDB 전용)."""
        if self.db_config.db_type != "duckdb":
            raise NotImplementedError("Arrow 반환은 DuckDB에서만 지원합니다.")

        sql = self._resolve_query(query_name)

        if isinstance(params, dict):
            sql, params = self._convert_named_params(sql, params)

        conn = self._get_conn_duckdb()
        result = conn.execute(sql, list(params) if isinstance(params, tuple) else params)
        return result.arrow()

    # -- file readers --

    def read_csv(self, file_path: str, **kwargs: Any) -> pd.DataFrame:
        """CSV 파일을 읽어 DataFrame을 반환한다."""
        return pd.read_csv(file_path, **kwargs)

    def read_excel(self, file_path: str, **kwargs: Any) -> pd.DataFrame:
        """Excel 파일을 읽어 DataFrame을 반환한다."""
        return pd.read_excel(file_path, **kwargs)

    # -- private methods --

    def _execute_sqlite(self, query: str, params) -> pd.DataFrame:
        """SQLite3 쿼리 실행 (커넥션 캐싱)"""
        conn = self._get_conn_sqlite()
        return pd.read_sql_query(query, conn, params=params)

    def _execute_duckdb(self, query: str, params) -> pd.DataFrame:
        """DuckDB 네이티브 쿼리 실행 (커넥션 캐싱)

        fetchnumpy() → pd.DataFrame(): pandas 블록 통합(consolidation) 생략으로
        wide 테이블(60+ 컬럼) 로딩 성능이 향상된다.
        """
        conn = self._get_conn_duckdb()
        p = list(params) if isinstance(params, (tuple, list)) else params
        result = conn.execute(query, p)
        return pd.DataFrame(result.fetchnumpy())
