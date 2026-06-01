"""
database/redis_client.py
────────────────────────
Redis hot-state client for sub-millisecond access to the latest
1-minute state vector during live inference.

The client stores the latest state as a Redis hash (field → float string)
under the key  `btc:state:latest`  and keeps a circular buffer of the last
N rows as a sorted set ordered by Unix-ms timestamp.

Gracefully degrades to an in-memory dict when Redis is unavailable.

Public surface
──────────────
    RedisClient(host, port, password)
        .push_latest(row: pd.Series)
        .get_latest()          → dict
        .push_buffer(df)
        .get_buffer(n)         → pd.DataFrame
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_KEY_LATEST  = "btc:state:latest"
_KEY_BUFFER  = "btc:state:buffer"
_BUFFER_MAX  = 1440          # keep last 24 h of 1-min rows


class RedisClient:
    """Thin Redis wrapper with in-memory fallback."""

    def __init__(self, host: str = "localhost", port: int = 6379,
                 password: Optional[str] = None, db: int = 0):
        self._r         = None
        self._available = False
        self._mem_latest: dict = {}
        self._mem_buffer: list = []
        self._connect(host, port, password, db)

    def _connect(self, host, port, password, db) -> None:
        try:
            import redis
            r = redis.Redis(host=host, port=port, password=password,
                            db=db, decode_responses=True,
                            socket_connect_timeout=2)
            r.ping()
            self._r         = r
            self._available = True
            logger.info("Redis connected: %s:%s", host, port)
        except Exception as exc:
            logger.warning("Redis unavailable (in-memory fallback): %s", exc)

    # ── Latest state (hash) ───────────────────────────────────────────────────

    def push_latest(self, row: pd.Series) -> None:
        """Store the most recent state vector."""
        payload = {k: str(v) for k, v in row.items() if pd.notna(v)}
        if self._available:
            self._r.hset(_KEY_LATEST, mapping=payload)
            self._r.expire(_KEY_LATEST, 3600)       # TTL 1 h
        else:
            self._mem_latest = payload

    def get_latest(self) -> dict:
        """Retrieve the latest state vector as a float dict."""
        if self._available:
            raw = self._r.hgetall(_KEY_LATEST)
        else:
            raw = self._mem_latest
        return {k: float(v) for k, v in raw.items() if v}

    # ── Rolling buffer (sorted set) ───────────────────────────────────────────

    def push_buffer(self, df: pd.DataFrame) -> None:
        """Push DataFrame rows into the circular buffer."""
        if self._available:
            pipe = self._r.pipeline()
            for ts, row in df.iterrows():
                score = ts.timestamp() * 1000           # ms epoch as score
                member = json.dumps(row.dropna().to_dict())
                pipe.zadd(_KEY_BUFFER, {member: score})
            # Trim to last _BUFFER_MAX entries
            pipe.zremrangebyrank(_KEY_BUFFER, 0, -(  _BUFFER_MAX + 1))
            pipe.execute()
        else:
            for ts, row in df.iterrows():
                self._mem_buffer.append((ts, row.to_dict()))
            self._mem_buffer = self._mem_buffer[-_BUFFER_MAX:]

    def get_buffer(self, n: int = 60) -> pd.DataFrame:
        """Retrieve the last `n` rows from the buffer as a DataFrame."""
        if self._available:
            raw = self._r.zrange(_KEY_BUFFER, -n, -1, withscores=False)
            rows = [json.loads(r) for r in raw]
            return pd.DataFrame(rows)
        else:
            recent = self._mem_buffer[-n:]
            if not recent:
                return pd.DataFrame()
            timestamps, rows = zip(*recent)
            df = pd.DataFrame(list(rows), index=list(timestamps))
            return df
