"""
database/clickhouse_client.py
──────────────────────────────
ClickHouse client wrapper for historical time-series persistence.

The schema uses a MergeTree table partitioned by month, ordered by timestamp
for fast time-range queries. The client gracefully degrades to a no-op when
ClickHouse is not available (development / mock mode).

Public surface
──────────────
    ClickHouseClient(host, port, user, password, db)
        .ensure_schema()
        .insert_state_matrix(df)
        .query_range(start, end)  → pd.DataFrame
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS btc_state_matrix
(
    timestamp           DateTime64(3, 'UTC'),
    -- LOB / Tape
    open                Float64,
    high                Float64,
    low                 Float64,
    close               Float64,
    volume              Float64,
    spread_proxy_pct    Float64,
    mid_price           Float64,
    body_size           Float64,
    upper_wick          Float64,
    lower_wick          Float64,
    candle_range        Float64,
    vol_ma_20           Float64,
    vol_ratio           Float64,
    vwap                Float64,
    buy_pressure        Float64,
    sell_pressure       Float64,
    net_buy_vol         Float64,
    net_sell_vol        Float64,
    ret_1m              Float64,
    ret_5m              Float64,
    ret_15m             Float64,
    ret_1h              Float64,
    vol_1h              Float64,
    vol_4h              Float64,
    -- On-Chain (daily, ffilled to 1-min)
    exchange_netflow_btc   Float64,
    whale_accumulation_btc Float64,
    exchange_reserve_btc   Float64,
    miner_outflow_btc      Float64,
    netflow_zscore_7d      Float64,
    whale_acc_7d_chg       Float64,
    reserve_pct_chg_7d     Float64,
    -- Institutional (daily, ffilled to 1-min)
    cme_basis_pct          Float64,
    etf_net_inflow_usd_m   Float64,
    etf_flow_7d_sum        Float64,
    cme_basis_zscore_30d   Float64,
    -- Cross-pillar composite
    btc_pressure_score     Float64
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY timestamp
SETTINGS index_granularity = 8192;
"""

_INSERT_BATCH = 50_000   # rows per insert call


class ClickHouseClient:
    """Thin wrapper around clickhouse-driver with graceful degradation."""

    def __init__(self, host: str = "localhost", port: int = 9000,
                 user: str = "default", password: str = "",
                 database: str = "btc_engine"):
        self._kwargs = dict(host=host, port=port, user=user,
                            password=password, database=database)
        self._client = None
        self._available = False
        self._connect()

    def _connect(self) -> None:
        try:
            from clickhouse_driver import Client
            # Inject short connect and send/receive timeouts to prevent socket hangs
            conn_params = {**self._kwargs, "connect_timeout": 1.0, "send_receive_timeout": 1.0}
            c = Client(**conn_params)
            c.execute("SELECT 1")
            self._client = c
            self._available = True
            logger.info("ClickHouse connected: %s:%s",
                        self._kwargs["host"], self._kwargs["port"])
        except Exception as exc:
            logger.warning("ClickHouse unavailable (mock mode): %s", exc)
            self._available = False

    # ── Schema ────────────────────────────────────────────────────────────────

    def ensure_schema(self) -> None:
        if not self._available:
            logger.info("[ClickHouse mock] ensure_schema no-op.")
            return
        self._client.execute(_CREATE_TABLE_SQL)
        logger.info("ClickHouse schema ensured.")

    # ── Write ─────────────────────────────────────────────────────────────────

    def insert_state_matrix(self, df: pd.DataFrame) -> int:
        """Insert DataFrame rows into ClickHouse. Returns rows written."""
        if not self._available:
            logger.info("[ClickHouse mock] insert_state_matrix: %d rows (no-op).",
                        len(df))
            return len(df)

        df_reset = df.reset_index().rename(columns={"index": "timestamp"})
        numeric_cols = [c for c in df_reset.columns
                        if c != "timestamp" and df_reset[c].dtype != object]
        cols = ["timestamp"] + numeric_cols
        data = df_reset[cols].values.tolist()

        total = 0
        for i in range(0, len(data), _INSERT_BATCH):
            batch = data[i:i + _INSERT_BATCH]
            self._client.execute(
                f"INSERT INTO btc_state_matrix ({', '.join(cols)}) VALUES",
                batch,
            )
            total += len(batch)
            logger.debug("Inserted %d/%d rows into ClickHouse.", total, len(data))

        logger.info("ClickHouse insert complete: %d rows.", total)
        return total

    # ── Read ──────────────────────────────────────────────────────────────────

    def query_range(self, start: datetime, end: datetime) -> pd.DataFrame:
        if not self._available:
            logger.info("[ClickHouse mock] query_range no-op → empty DataFrame.")
            return pd.DataFrame()

        sql = (
            "SELECT * FROM btc_state_matrix "
            f"WHERE timestamp >= '{start.isoformat()}' "
            f"  AND timestamp <  '{end.isoformat()}' "
            "ORDER BY timestamp"
        )
        rows, cols_meta = self._client.execute(sql, with_column_types=True)
        col_names = [c[0] for c in cols_meta]
        df = pd.DataFrame(rows, columns=col_names)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        return df
