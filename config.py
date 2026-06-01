"""
config.py
──────────
Centralised configuration for the BTC Predictive Engine.
Reads from environment variables (.env file) with sane defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env if present
load_dotenv(Path(__file__).parent / ".env", override=False)


class Config:
    # ── Exchange ──────────────────────────────────────────────────────────────
    BINANCE_API_KEY    : str = os.getenv("BINANCE_API_KEY", "")
    BINANCE_API_SECRET : str = os.getenv("BINANCE_API_SECRET", "")

    # ── On-Chain ──────────────────────────────────────────────────────────────
    CRYPTOQUANT_API_KEY: str = os.getenv("CRYPTOQUANT_API_KEY", "")
    GLASSNODE_API_KEY  : str = os.getenv("GLASSNODE_API_KEY", "")

    # ── ClickHouse ────────────────────────────────────────────────────────────
    CLICKHOUSE_HOST    : str = os.getenv("CLICKHOUSE_HOST", "localhost")
    CLICKHOUSE_PORT    : int = int(os.getenv("CLICKHOUSE_PORT", "9000"))
    CLICKHOUSE_USER    : str = os.getenv("CLICKHOUSE_USER", "default")
    CLICKHOUSE_PASSWORD: str = os.getenv("CLICKHOUSE_PASSWORD", "")
    CLICKHOUSE_DB      : str = os.getenv("CLICKHOUSE_DB", "btc_engine")

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_HOST         : str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT         : int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_PASSWORD     : str = os.getenv("REDIS_PASSWORD", "")

    # ── App ───────────────────────────────────────────────────────────────────
    LOG_LEVEL          : str = os.getenv("LOG_LEVEL", "INFO")
    ENV                : str = os.getenv("ENV", "development")

    # ── Ingestion ─────────────────────────────────────────────────────────────
    DEFAULT_LOOKBACK_DAYS: int = int(os.getenv("DEFAULT_LOOKBACK_DAYS", "365"))


cfg = Config()
