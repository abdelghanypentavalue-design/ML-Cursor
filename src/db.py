from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import JSON, Boolean, Column, DateTime, Float, MetaData, String, Table, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.sql import text

from src.config import Settings

ML_SCHEMA = "ml"


def get_engine(settings: Settings) -> Engine:
    return create_engine(settings.sqlalchemy_url, pool_pre_ping=True, future=True)


def ensure_schema(engine: Engine, schema: str = ML_SCHEMA) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema};"))


def write_dataframe(
    engine: Engine,
    df: pd.DataFrame,
    table_name: str,
    schema: str = ML_SCHEMA,
    if_exists: str = "replace",
) -> None:
    ensure_schema(engine, schema=schema)
    df.to_sql(
        table_name,
        engine,
        schema=schema,
        if_exists=if_exists,
        index=False,
        method="multi",
        chunksize=2000,
    )


def read_dataframe(engine: Engine, query: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    with engine.begin() as conn:
        return pd.read_sql(text(query), conn, params=params)


@dataclass(frozen=True)
class ModelResult:
    run_id: str
    model_name: str
    is_best: bool
    cv_f1: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    best_params: dict[str, Any]
    notes: str | None = None
    created_at: datetime = datetime.now(timezone.utc)


def model_results_table(metadata: MetaData, schema: str = ML_SCHEMA) -> Table:
    return Table(
        "model_results",
        metadata,
        Column("run_id", String(64), nullable=False),
        Column("model_name", String(128), nullable=False),
        Column("is_best", Boolean, nullable=False),
        Column("cv_f1", Float, nullable=False),
        Column("test_accuracy", Float, nullable=False),
        Column("test_precision", Float, nullable=False),
        Column("test_recall", Float, nullable=False),
        Column("test_f1", Float, nullable=False),
        Column("best_params", JSON, nullable=False),
        Column("notes", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
        schema=schema,
    )


def ensure_results_table(engine: Engine, schema: str = ML_SCHEMA) -> None:
    ensure_schema(engine, schema=schema)
    metadata = MetaData(schema=schema)
    model_results_table(metadata, schema=schema)
    metadata.create_all(engine)


def insert_model_results(engine: Engine, results: list[ModelResult], schema: str = ML_SCHEMA) -> None:
    ensure_results_table(engine, schema=schema)
    metadata = MetaData(schema=schema)
    table = model_results_table(metadata, schema=schema)

    rows = []
    for r in results:
        d = asdict(r)
        rows.append(d)

    with engine.begin() as conn:
        conn.execute(table.insert(), rows)
