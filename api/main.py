# -*- coding: utf-8 -*-
"""
api/main.py
────────────
Production FastAPI server for the BTC Multi-Horizon Predictive Engine.

Endpoints
─────────
  GET  /api/v1/signals/btc   → Unified multi-horizon signal payload
  GET  /health               → Liveness probe
  GET  /api/v1/schema        → Feature schema (48-column list)
  GET  /api/v1/metrics       → Request counters & uptime
  GET  /docs                 → Swagger UI (auto-generated)

State flow per request
──────────────────────
  1. Pull latest 1-min feature vector from Redis (hot state)
     └─ Fallback: synthetic mock row if Redis unavailable
  2. InferenceEngine.predict() → raw log-returns (5 horizons, <10ms)
  3. apply_risk_filter()       → directions + confidence
  4. Build and return JSON payload

Sequence buffer
───────────────
  GRU models require 60 consecutive 1-min rows.
  We maintain a rolling deque in memory (HISTORY_BUFFER).
  On cold start (< 60 rows) the buffer is zero-padded automatically
  inside inference.py.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Encoding fix for Windows consoles ────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, Field

# Ensure project root is on path
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.inference import engine
from api.risk import apply_risk_filter, get_raw_vol_1h

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
REDIS_URL        = os.getenv("REDIS_URL",        "redis://localhost:6379/0")
REDIS_STATE_KEY  = os.getenv("REDIS_STATE_KEY",  "btc:state:latest")
SEQ_BUFFER_LEN   = 60          # minutes of history for GRU models
FEAT_DIR         = ROOT / "data" / "features"


# ── Rolling history buffer (in-memory, for GRU sequence input) ────────────────
HISTORY_BUFFER: deque[list[float]] = deque(maxlen=SEQ_BUFFER_LEN)

# ── Request counters ──────────────────────────────────────────────────────────
_metrics: dict[str, Any] = {
    "requests_total":    0,
    "requests_ok":       0,
    "requests_error":    0,
    "avg_latency_ms":    0.0,
    "_latency_sum":      0.0,
    "server_start_utc":  datetime.now(timezone.utc).isoformat(),
}

# ── Redis availability cache (avoids 50ms timeout on every request) ───────────
_redis_available:     bool  = True
_redis_last_fail_ts:  float = 0.0
_REDIS_RETRY_SECS:    float = 30.0   # retry Redis after 30 seconds


# ── Pydantic response models ──────────────────────────────────────────────────

class HorizonPrediction(BaseModel):
    direction:           str   = Field(..., examples=["LONG"])
    expected_return_pct: float = Field(..., examples=[0.45])
    confidence:          str   = Field(..., examples=["HIGH"])


class SignalResponse(BaseModel):
    request_id:       str
    timestamp:        str
    asset:            str
    current_price:    float
    predictions:      dict[str, HorizonPrediction]
    composite_signal: str
    composite_score:  float
    inference_ms:     float
    data_source:      str
    volatility_1h:    float = Field(..., examples=[0.0012])
    alerts:           list[dict] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status:       str
    models_ready: list[str]
    uptime_s:     float


# ── Redis / mock state helpers ────────────────────────────────────────────────

_feature_cols: list[str] = []

def _load_feature_cols() -> list[str]:
    global _feature_cols
    if _feature_cols:
        return _feature_cols
    meta = FEAT_DIR / "feature_meta.json"
    if meta.exists():
        with open(meta) as f:
            _feature_cols = json.load(f).get("feature_columns", [])
    return _feature_cols


def _mock_state_row() -> dict:
    """
    Generate a realistic synthetic 1-min BTC state row for demo purposes.
    Uses the scaler mean/std from training to produce plausible scaled values.
    Falls back to zeros if scaler not found.
    """
    cols = _load_feature_cols()
    n    = len(cols) or 48
    # Gaussian noise around zero (features are StandardScaler-normalised)
    rng  = np.random.default_rng(seed=int(time.time()) % 10_000)
    vals = rng.normal(0.0, 0.5, size=n).tolist()
    state = {c: v for c, v in zip(cols, vals)}
    # Occasionally inject outliers for front-end alerts demonstration
    if rng.random() < 0.25:
        anomaly_feat = rng.choice(["ob_imbalance", "exchange_netflow_btc", "whale_accumulation_btc"])
        state[anomaly_feat] = float(rng.choice([-2.5, 2.5]))
    return state


async def _get_state_from_redis() -> tuple[dict | None, float]:
    """
    Try to fetch latest BTC state from Redis.
    Falls back to data/latest_state.json if Redis is offline.
    Returns (state_dict, current_price) or (None, 0.0) if unavailable.
    """
    global _redis_available, _redis_last_fail_ts

    # 1. Try Redis first
    if _redis_available:
        if (time.monotonic() - _redis_last_fail_ts) >= _REDIS_RETRY_SECS:
            try:
                import redis.asyncio as aioredis
                r = aioredis.from_url(REDIS_URL, socket_connect_timeout=0.05,
                                      socket_timeout=0.05)
                raw = await r.get(REDIS_STATE_KEY)
                await r.aclose()
                if raw:
                    data  = json.loads(raw)
                    price = float(data.get("close", data.get("price", 0.0)))
                    return data, price
            except Exception:
                _redis_available    = False
                _redis_last_fail_ts = time.monotonic()
                log.warning("Redis connection failed. Falling back to local file.")

    # 2. Local latest_state.json fallback
    try:
        state_file = ROOT / "data" / "latest_state.json"
        if state_file.exists():
            data = json.loads(state_file.read_text(encoding="utf-8"))
            price = float(data.get("close", data.get("price", 0.0)))
            return data, price
    except Exception as exc:
        log.warning("Local state file fallback failed: %s", exc)

    return None, 0.0


def _state_to_feature_vector(state: dict) -> np.ndarray:
    """Convert state dict → ordered float32 array matching training feature order."""
    cols = _load_feature_cols()
    vec  = [float(state.get(c, 0.0)) for c in cols]
    return np.array(vec, dtype=np.float32)


def _generate_signal_payload(state: dict, current_price: float, data_source: str) -> dict:
    t_start = time.perf_counter()
    x_flat = _state_to_feature_vector(state)
    if len(x_flat) == 0:
        raise ValueError("Feature columns not configured.")

    # Update rolling history for GRU sequence
    HISTORY_BUFFER.append(x_flat.tolist())
    seq_buffer = np.array(list(HISTORY_BUFFER), dtype=np.float32)

    # Inference
    raw_preds = engine.predict(x_flat, seq_buffer)

    # Risk filter
    payload = apply_risk_filter(raw_preds, state)
    inference_ms = (time.perf_counter() - t_start) * 1000

    predictions = {
        h: HorizonPrediction(
            direction           = sig.direction,
            expected_return_pct = sig.expected_return_pct,
            confidence          = sig.confidence if sig.confidence != "NONE" else "LOW",
        )
        for h, sig in payload.horizon_signals.items()
    }

    # Calculate raw 1h volatility and alerts
    raw_vol = get_raw_vol_1h(state)
    alerts = []
    
    # Check ob_imbalance (LOB anomaly)
    ob_imbalance = float(state.get("ob_imbalance", 0.0))
    if abs(ob_imbalance) > 2.0:
        entry = current_price
        direction = "LONG" if ob_imbalance > 0 else "SHORT"
        sl = current_price * 0.985 if direction == "LONG" else current_price * 1.015
        tp = current_price * 1.045 if direction == "LONG" else current_price * 0.955
        alerts.append({
            "type": "LOB Alert",
            "feature": "ob_imbalance",
            "value": round(ob_imbalance, 2),
            "direction": direction,
            "message": f"Orderbook imbalance at {ob_imbalance:.2f} standard deviations.",
            "setup": {
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2)
            }
        })
        
    # Check exchange_netflow_btc (Whale activity anomaly)
    exchange_netflow = float(state.get("exchange_netflow_btc", 0.0))
    if abs(exchange_netflow) > 2.0:
        entry = current_price
        direction = "SHORT" if exchange_netflow > 0 else "LONG"
        sl = current_price * 0.985 if direction == "LONG" else current_price * 1.015
        tp = current_price * 1.045 if direction == "LONG" else current_price * 0.955
        alerts.append({
            "type": "Whale Alert",
            "feature": "exchange_netflow_btc",
            "value": round(exchange_netflow, 2),
            "direction": direction,
            "message": f"Net exchange flow spike at {exchange_netflow:.2f} standard deviations.",
            "setup": {
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2)
            }
        })

    # Check whale_accumulation_btc (Whale activity anomaly)
    whale_accumulation = float(state.get("whale_accumulation_btc", 0.0))
    if abs(whale_accumulation) > 2.0:
        entry = current_price
        direction = "LONG" if whale_accumulation > 0 else "SHORT"
        sl = current_price * 0.985 if direction == "LONG" else current_price * 1.015
        tp = current_price * 1.045 if direction == "LONG" else current_price * 0.955
        alerts.append({
            "type": "Whale Alert",
            "feature": "whale_accumulation_btc",
            "value": round(whale_accumulation, 2),
            "direction": direction,
            "message": f"Whale accumulation outlier at {whale_accumulation:.2f} standard deviations.",
            "setup": {
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2)
            }
        })

    return {
        "request_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asset": "BTC-USD",
        "current_price": current_price,
        "predictions": predictions,
        "composite_signal": payload.composite_signal,
        "composite_score": payload.composite_score,
        "inference_ms": round(inference_ms, 2),
        "data_source": data_source,
        "volatility_1h": float(raw_vol),
        "alerts": alerts,
    }


_bot_process: subprocess.Popen | None = None
_bot_lock = asyncio.Lock()

def is_bot_running() -> bool:
    global _bot_process
    return _bot_process is not None and _bot_process.poll() is None


def _read_paper_state() -> dict:
    state_file = ROOT / "execution" / "paper_state.json"
    if state_file.exists():
        try:
            with open(state_file) as f:
                return json.load(f)
        except Exception:
            pass
    # Return default empty state if file not found or error
    return {
        "active_position": None,
        "initial_equity": 10000.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "equity_balance": 10000.0,
        "total_trades": 0,
        "win_rate": 0.0,
        "closed_trades": [],
        "last_update": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        try:
            self.active_connections.remove(websocket)
        except ValueError:
            pass

    async def broadcast(self, message: str):
        async def send(conn: WebSocket):
            try:
                await conn.send_text(message)
            except Exception:
                pass
        
        if self.active_connections:
            await asyncio.gather(*(send(conn) for conn in self.active_connections), return_exceptions=True)



manager = ConnectionManager()


async def _process_and_broadcast_state(data_str: str, source: str):
    try:
        state = json.loads(data_str)
        current_price = float(state.get("close", state.get("price", 0.0)))
        
        # Generate prediction using the same engine
        signal_payload = _generate_signal_payload(state, current_price, source)
        
        # Read paper trading state
        paper_state = _read_paper_state()
        paper_state["bot_active"] = is_bot_running()
        
        # Build WebSocket broadcast payload
        broadcast_payload = {
            "type": "state_update",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "signal_data": signal_payload,
            "paper_trading": paper_state
        }
        
        # We need custom serialization helper for Pydantic models in websocket json
        def json_serial(obj):
            if isinstance(obj, BaseModel):
                return obj.model_dump()
            raise TypeError("Type not serializable")
            
        await manager.broadcast(json.dumps(broadcast_payload, default=json_serial))
        log.info(f"Broadcasted state update (source={source}, price={current_price}) to {len(manager.active_connections)} clients")
    except Exception as e:
        log.error(f"Error in _process_and_broadcast_state: {e}", exc_info=True)


async def state_broadcaster_task():
    import redis.asyncio as aioredis
    from redis.exceptions import ConnectionError, TimeoutError
    log.info("Starting State Broadcaster task...")
    
    last_latest_mtime = 0.0
    last_paper_mtime = 0.0
    
    state_file = ROOT / "data" / "latest_state.json"
    paper_file = ROOT / "execution" / "paper_state.json"
    
    # Pre-populate mtimes
    if state_file.exists():
        try:
            last_latest_mtime = state_file.stat().st_mtime
        except Exception:
            pass
    if paper_file.exists():
        try:
            last_paper_mtime = paper_file.stat().st_mtime
        except Exception:
            pass

    r_conn = None
    pubsub = None

    while True:
        try:
            # 1. Attempt connection if Redis is active and not yet connected
            if _redis_available and pubsub is None:
                try:
                    r_conn = aioredis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5)
                    await r_conn.ping()
                    pubsub = r_conn.pubsub()
                    await pubsub.subscribe("btc:state:channel")
                    log.info("Subscribed to Redis btc:state:channel successfully.")
                except Exception:
                    pubsub = None
                    if r_conn:
                        await r_conn.aclose()
                        r_conn = None

            # 2. Check for Redis message if pubsub is active
            if pubsub is not None:
                try:
                    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.1)
                    if message and message["type"] == "message":
                        data_str = message["data"]
                        await _process_and_broadcast_state(data_str, "redis")
                except (ConnectionError, TimeoutError, Exception) as re:
                    log.warning(f"Redis Pub/Sub error: {re}. Disconnecting Redis and falling back to file polling.")
                    pubsub = None
                    if r_conn:
                        try:
                            await r_conn.aclose()
                        except Exception:
                            pass
                        r_conn = None

            # 3. Always check local files (latest_state.json and paper_state.json)
            latest_changed = False
            if state_file.exists():
                try:
                    mtime = state_file.stat().st_mtime
                    if mtime > last_latest_mtime:
                        last_latest_mtime = mtime
                        latest_changed = True
                except Exception:
                    pass

            paper_changed = False
            if paper_file.exists():
                try:
                    mtime = paper_file.stat().st_mtime
                    if mtime > last_paper_mtime:
                        last_paper_mtime = mtime
                        paper_changed = True
                except Exception:
                    pass

            # 4. Broadcast if either file changed
            if latest_changed or paper_changed:
                try:
                    if state_file.exists():
                        data_str = state_file.read_text(encoding="utf-8")
                        await _process_and_broadcast_state(data_str, "redis" if pubsub is not None else "file")
                except Exception as fe:
                    log.error(f"Error reading local state file for broadcast: {fe}")

            # Sleep 500ms to keep it highly responsive without burning CPU
            await asyncio.sleep(0.5)

        except asyncio.CancelledError:
            if pubsub:
                try:
                    await pubsub.unsubscribe()
                except Exception:
                    pass
            if r_conn:
                try:
                    await r_conn.aclose()
                except Exception:
                    pass
            break
        except Exception as e:
            log.error(f"Unexpected error in state_broadcaster_task: {e}")
            await asyncio.sleep(1.0)



# ── Lifespan: load models on startup ─────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("=== BTC Engine API — Starting up ===")
    engine.load()
    log.info("=== Models ready: %s ===", engine.loaded_models)
    
    # Spawn background state broadcaster
    broadcaster_task = asyncio.create_task(state_broadcaster_task())

    # Warm up database clients in a worker thread to avoid blocking HTTP requests
    async def warm_db_clients():
        try:
            log.info("Pre-warming database client connection caches...")
            await asyncio.to_thread(get_clickhouse_client)
            await asyncio.to_thread(get_redis_client)
            log.info("Database client pre-warming completed.")
        except Exception as e:
            log.warning(f"Error pre-warming database clients: {e}")

    asyncio.create_task(warm_db_clients())
    
    yield
    
    log.info("=== BTC Engine API — Shutting down ===")
    broadcaster_task.cancel()
    try:
        await broadcaster_task
    except asyncio.CancelledError:
        pass

    global _bot_process
    if _bot_process is not None:
        log.info("Terminating paper bot process on API shutdown...")
        try:
            _bot_process.terminate()
            _bot_process.wait(timeout=3)
        except Exception as e:
            log.warning(f"Error terminating paper bot: {e}")
            try:
                _bot_process.kill()
            except Exception:
                pass


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "BTC Multi-Horizon Predictive Engine",
    description = (
        "Production inference API serving 5-horizon BTC directional signals "
        "from a LightGBM + GRU+Attention ensemble. Data pillars: LOB, On-Chain, Institutional."
    ),
    version     = "2.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Middleware: latency tracking ──────────────────────────────────────────────

@app.middleware("http")
async def _track_latency(request: Request, call_next):
    t0       = time.perf_counter()
    response = await call_next(request)
    elapsed  = (time.perf_counter() - t0) * 1000
    response.headers["X-Inference-Ms"] = f"{elapsed:.2f}"
    return response


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Liveness + readiness probe."""
    uptime = (datetime.now(timezone.utc) -
              datetime.fromisoformat(_metrics["server_start_utc"])).total_seconds()
    return HealthResponse(
        status       = "ok" if engine.is_ready else "degraded",
        models_ready = engine.loaded_models,
        uptime_s     = round(uptime, 1),
    )


@app.get("/api/v1/schema", tags=["System"])
async def schema():
    """Return the 48-feature input schema expected by the engine."""
    cols = _load_feature_cols()
    return {"n_features": len(cols), "feature_columns": cols,
            "note": "All features must be StandardScaler-normalised (fit on training data)."}


@app.get("/api/v1/metrics", tags=["System"])
async def metrics():
    """Request counters and latency statistics."""
    return {**{k: v for k, v in _metrics.items() if not k.startswith("_")},
            "models_loaded": engine.loaded_models}


@app.get(
    "/api/v1/signals/btc",
    response_model   = SignalResponse,
    tags             = ["Signals"],
    summary          = "Get multi-horizon BTC directional signals",
    response_description = "Unified signal payload for all 5 prediction horizons",
)
async def get_btc_signals() -> SignalResponse:
    """
    **Main endpoint.**

    Pulls the latest 1-min BTC state vector, runs it through all 5 ONNX
    models (Engine A: LightGBM, Engine B: GRU+Attention), applies the
    fee-aware risk filter, and returns structured directional signals.

    - Redis hot-state is used if available
    - Falls back to a synthetic mock row for demonstration
    """
    _metrics["requests_total"] += 1
    state, current_price = await _get_state_from_redis()
    data_source = "redis"

    if state is None:
        state        = _mock_state_row()
        current_price = round(float(np.random.uniform(60_000, 110_000)), 2)
        data_source  = "mock"

    try:
        resp_data = _generate_signal_payload(state, current_price, data_source)
        _metrics["requests_ok"]    += 1
        _metrics["_latency_sum"]   += resp_data["inference_ms"]
        _metrics["avg_latency_ms"]  = round(
            _metrics["_latency_sum"] / _metrics["requests_ok"], 2
        )
        return SignalResponse(**resp_data)
    except Exception as exc:
        _metrics["requests_error"] += 1
        log.error("Inference error in API endpoint: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")


_ch_client = None
_redis_client = None


def get_clickhouse_client():
    global _ch_client
    if _ch_client is None:
        from database.clickhouse_client import ClickHouseClient
        from config import cfg
        _ch_client = ClickHouseClient(
            host=cfg.CLICKHOUSE_HOST,
            port=cfg.CLICKHOUSE_PORT,
            user=cfg.CLICKHOUSE_USER,
            password=cfg.CLICKHOUSE_PASSWORD,
            database=cfg.CLICKHOUSE_DB
        )
    return _ch_client


def get_redis_client():
    global _redis_client
    if _redis_client is None:
        from database.redis_client import RedisClient
        from config import cfg
        _redis_client = RedisClient(
            host=cfg.REDIS_HOST,
            port=cfg.REDIS_PORT,
            password=cfg.REDIS_PASSWORD
        )
    return _redis_client


def fetch_candles_from_clickhouse(timeframe: str) -> list[dict]:
    ch_intervals = {
        "5m": "5 MINUTE",
        "15m": "15 MINUTE",
        "1h": "1 HOUR",
        "4h": "4 HOUR",
        "24h": "1 DAY"
    }
    interval = ch_intervals.get(timeframe)
    if not interval:
        return []
    
    try:
        ch = get_clickhouse_client()
        if ch._available and ch._client:
            sql = f"""
            SELECT
                toUnixTimestamp(toStartOfInterval(timestamp, INTERVAL {interval})) AS time,
                argMin(open, timestamp) AS open,
                max(high) AS high,
                min(low) AS low,
                argMax(close, timestamp) AS close,
                sum(volume) AS volume
            FROM btc_state_matrix
            GROUP BY time
            ORDER BY time ASC
            LIMIT 500
            """
            rows = ch._client.execute(sql)
            if rows:
                return [
                    {
                        "time": int(r[0]),
                        "open": float(r[1]),
                        "high": float(r[2]),
                        "low": float(r[3]),
                        "close": float(r[4]),
                        "volume": float(r[5])
                    }
                    for r in rows
                ]
    except Exception as e:
        log.warning(f"Failed to query candles from ClickHouse: {e}")
    return []


def fetch_candles_from_redis(timeframe: str) -> list[dict]:
    import pandas as pd
    try:
        r_client = get_redis_client()
        if not r_client._available:
            return []
        df = r_client.get_buffer(1440)
        if df is not None and not df.empty and 'open' in df.columns:
            if not isinstance(df.index, pd.DatetimeIndex):
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
                    df = df.set_index('timestamp')
                else:
                    df.index = pd.to_datetime(df.index, utc=True)
            tf_map = {
                "5m": "5Min",
                "15m": "15Min",
                "1h": "1H",
                "4h": "4H",
                "24h": "24H"
            }
            resampled = df.resample(tf_map.get(timeframe, "1H")).agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }).dropna()
            
            candles = []
            for ts, row in resampled.iterrows():
                candles.append({
                    "time": int(ts.timestamp()),
                    "open": float(row['open']),
                    "high": float(row['high']),
                    "low": float(row['low']),
                    "close": float(row['close']),
                    "volume": float(row['volume'])
                })
            return candles
    except Exception as e:
        log.warning(f"Failed to query candles from Redis: {e}")
    return []


async def fetch_candles_fallback(timeframe: str) -> list[dict]:
    binance_intervals = {
        "5m": "5m",
        "15m": "15m",
        "1h": "1h",
        "4h": "4h",
        "24h": "1d"
    }
    interval = binance_intervals.get(timeframe, "1h")
    url = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval={interval}&limit=500"
    try:
        import httpx
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                candles = []
                for item in data:
                    candles.append({
                        "time": int(item[0]) // 1000,
                        "open": float(item[1]),
                        "high": float(item[2]),
                        "low": float(item[3]),
                        "close": float(item[4]),
                        "volume": float(item[5])
                    })
                return candles
    except Exception as e:
        log.warning(f"Error fetching candles from Binance: {e}. Generating mock candles.")
    
    # Ultimate Mock Candle Fallback if internet/Binance is offline
    import time
    import random
    now_s = int(time.time())
    tf_minutes = {
        "5m": 5,
        "15m": 15,
        "1h": 60,
        "4h": 240,
        "24h": 1440
    }.get(timeframe, 60)
    
    candles = []
    price = 93000.0
    for i in range(120, 0, -1):
        t = now_s - i * tf_minutes * 60
        change = random.uniform(-50.0, 50.0)
        c_open = price
        c_close = price + change
        c_high = max(c_open, c_close) + random.uniform(0, 20.0)
        c_low = min(c_open, c_close) - random.uniform(0, 20.0)
        candles.append({
            "time": t,
            "open": float(c_open),
            "high": float(c_high),
            "low": float(c_low),
            "close": float(c_close),
            "volume": float(random.uniform(5.0, 50.0))
        })
        price = c_close
    return candles


@app.get("/api/v1/candles", tags=["Dashboard"])
async def get_candles(timeframe: str = "1h"):
    """
    Get historical candles for the specified timeframe.
    Timeframes supported: 5m, 15m, 1h, 4h, 24h.
    Checks ClickHouse -> Redis -> Binance fallback.
    """
    if timeframe not in ("5m", "15m", "1h", "4h", "24h"):
        raise HTTPException(status_code=400, detail="Invalid timeframe. Must be 5m, 15m, 1h, 4h, or 24h.")
    
    # 1. ClickHouse
    candles = fetch_candles_from_clickhouse(timeframe)
    if candles:
        log.info(f"Served {len(candles)} candles for timeframe {timeframe} from ClickHouse.")
        return candles
        
    # 2. Redis
    candles = fetch_candles_from_redis(timeframe)
    if candles:
        log.info(f"Served {len(candles)} candles for timeframe {timeframe} from Redis.")
        return candles
        
    # 3. Binance fallback
    candles = await fetch_candles_fallback(timeframe)
    if candles:
        log.info(f"Served {len(candles)} candles for timeframe {timeframe} from Binance fallback.")
        return candles
        
    raise HTTPException(status_code=500, detail="Failed to retrieve candles from any source.")


@app.get("/api/v1/bot/status", tags=["Paper Trading"])
async def get_bot_status():
    """Query if the paper trading bot subprocess is alive."""
    return {"active": is_bot_running()}


@app.post("/api/v1/bot/toggle", tags=["Paper Trading"])
async def toggle_bot():
    """Start or stop the background paper bot subprocess."""
    global _bot_process
    async with _bot_lock:
        if is_bot_running():
            log.info("Stopping paper bot process...")
            _bot_process.terminate()
            try:
                _bot_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                log.warning("Paper bot process did not terminate. Killing...")
                _bot_process.kill()
                _bot_process.wait()
            _bot_process = None
            log.info("Paper bot process stopped.")
            active = False
        else:
            log.info("Starting paper bot process...")
            cmd = [sys.executable, str(ROOT / "execution" / "paper_bot.py")]
            log_file = ROOT / "data" / "paper_bot.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_fp = open(log_file, "a", encoding="utf-8")
            _bot_process = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=log_fp,
                stderr=subprocess.STDOUT
            )
            log.info("Paper bot process started with PID %s.", _bot_process.pid)
            active = True
            
        # Update paper_state.json with the new active state
        paper_state = _read_paper_state()
        paper_state["bot_active"] = active
        try:
            state_file = ROOT / "execution" / "paper_state.json"
            state_file.write_text(json.dumps(paper_state, indent=2))
        except Exception as e:
            log.warning(f"Failed to save paper state on bot toggle: {e}")
            
        # Also broadcast the new state immediately
        try:
            state_dict, current_price = await _get_state_from_redis()
            data_source = "redis"
            if state_dict is None:
                state_dict = _mock_state_row()
                current_price = 0.0
                data_source = "mock"
            signal_payload = _generate_signal_payload(state_dict, current_price, data_source)
            
            broadcast_payload = {
                "type": "state_update",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "signal_data": signal_payload,
                "paper_trading": paper_state
            }
            
            def json_serial(obj):
                if isinstance(obj, BaseModel):
                    return obj.model_dump()
                raise TypeError("Type not serializable")
                
            await manager.broadcast(json.dumps(broadcast_payload, default=json_serial))
        except Exception as e:
            log.error(f"Failed to broadcast update on bot toggle: {e}")

        return {"status": "success", "active": active}


@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
async def get_dashboard():
    """Serve the static HTML interface for the trading dashboard."""
    template_path = ROOT / "api" / "templates" / "index.html"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard template not found.")
    return HTMLResponse(content=template_path.read_text(encoding="utf-8"))


@app.get("/api/v1/paper/state", tags=["Paper Trading"])
async def get_paper_state():
    """Get the current paper trading state (active position, equity, closed trades)."""
    return _read_paper_state()


class TradeRequest(BaseModel):
    side: str = Field(..., examples=["LONG", "SHORT"])
    price: float = Field(..., examples=[93000.0])


@app.post("/api/v1/trade/manual", tags=["Paper Trading"])
@app.post("/api/v1/paper/trade", tags=["Paper Trading"])
async def execute_trade(req: TradeRequest):
    """Execute a manual paper trade (LONG, SHORT, or EXIT/opposite order)."""
    if req.side not in ("LONG", "SHORT"):
        raise HTTPException(status_code=400, detail="Invalid side. Must be LONG or SHORT.")

    # 1. Read current state
    paper_state = _read_paper_state()
    active_pos = paper_state.get("active_position")

    # Load all trades from CSV to have complete history
    all_trades = []
    trades_csv = ROOT / "execution" / "paper_trades.csv"
    if trades_csv.exists():
        try:
            import csv
            with open(trades_csv, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    all_trades.append(row)
        except Exception as e:
            log.warning("Failed to load trade history from CSV during manual trade: %s", e)

    # Calculate new state
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    size_usd = 1000.0
    fee_pct = 0.0005

    if not active_pos:
        # Open position
        entry_fee = size_usd * fee_pct
        btc_qty = (size_usd - entry_fee) / req.price
        active_pos = {
            "side": req.side,
            "entry_ts": now_str,
            "entry_price": req.price,
            "entry_signal": "MANUAL",
            "size_usd": size_usd,
            "entry_fee": entry_fee,
            "btc_qty": btc_qty,
            "unrealized_pnl": 0.0,
            "current_price": req.price
        }
        log.info(f"Manual order opened: {req.side} @ ${req.price:.2f}")
    else:
        # We have an active position.
        # If the requested side is opposite to active position, we CLOSE it.
        # If it is the same side, it's a duplicate request or invalid action.
        if active_pos["side"] == req.side:
            raise HTTPException(status_code=400, detail=f"Already in a {req.side} position.")

        # Close position
        entry_price = float(active_pos["entry_price"])
        btc_qty = float(active_pos["btc_qty"])
        entry_fee = float(active_pos["entry_fee"])

        exit_fee = size_usd * fee_pct
        fees_total = entry_fee + exit_fee

        if active_pos["side"] == "LONG":
            gross_pnl = (req.price / entry_price - 1) * size_usd
        else:
            gross_pnl = (1 - req.price / entry_price) * size_usd

        net_pnl = gross_pnl - fees_total
        net_pnl_pct = (net_pnl / size_usd) * 100

        entry_dt = datetime.strptime(active_pos["entry_ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        exit_dt = datetime.now(timezone.utc)
        hold_min = (exit_dt - entry_dt).total_seconds() / 60

        new_trade = {
            "side": active_pos["side"],
            "entry_ts": active_pos["entry_ts"],
            "exit_ts": now_str,
            "entry_price": entry_price,
            "exit_price": req.price,
            "entry_signal": active_pos.get("entry_signal", "MANUAL"),
            "exit_signal": "MANUAL",
            "size_usd": size_usd,
            "btc_qty": btc_qty,
            "gross_pnl_usd": gross_pnl,
            "fees_usd": fees_total,
            "net_pnl_usd": net_pnl,
            "net_pnl_pct": net_pnl_pct,
            "hold_minutes": hold_min
        }

        # Write to csv
        try:
            import csv
            trades_csv.parent.mkdir(parents=True, exist_ok=True)
            headers = ["side", "entry_ts", "exit_ts", "entry_price", "exit_price",
                       "entry_signal", "exit_signal", "size_usd", "btc_qty",
                       "gross_pnl_usd", "fees_usd", "net_pnl_usd", "net_pnl_pct", "hold_minutes"]
            is_new = not trades_csv.exists()
            with open(trades_csv, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                if is_new:
                    writer.writeheader()
                writer.writerow(new_trade)
            all_trades.append(new_trade)
            log.info(f"Manual order closed: {active_pos['side']} closed @ ${req.price:.2f}, Net P&L: ${net_pnl:.2f}")
        except Exception as e:
            log.error(f"Failed writing manual trade to CSV: {e}")
            raise HTTPException(status_code=500, detail="Failed to log trade to CSV")

        active_pos = None

    # Recalculate metrics
    initial_equity = 10000.0
    realized_pnl = sum(float(t["net_pnl_usd"]) for t in all_trades)

    unrealized_pnl = 0.0
    if active_pos:
        if active_pos["side"] == "LONG":
            unrealized_pnl = (req.price - active_pos["entry_price"]) * active_pos["btc_qty"]
        else:
            unrealized_pnl = (active_pos["entry_price"] - req.price) * active_pos["btc_qty"]
        active_pos["unrealized_pnl"] = unrealized_pnl
        active_pos["current_price"] = req.price

    equity_balance = initial_equity + realized_pnl + unrealized_pnl
    wins = sum(1 for t in all_trades if float(t["net_pnl_usd"]) > 0)
    win_rate = wins / len(all_trades) * 100 if all_trades else 0.0

    # format closed trades (convert string values to correct types for serialization)
    def clean_trade(t):
        return {
            "side": t["side"],
            "entry_ts": t["entry_ts"],
            "exit_ts": t["exit_ts"],
            "entry_price": float(t["entry_price"]),
            "exit_price": float(t["exit_price"]),
            "entry_signal": t.get("entry_signal", "MANUAL"),
            "exit_signal": t.get("exit_signal", "MANUAL"),
            "size_usd": float(t["size_usd"]),
            "btc_qty": float(t["btc_qty"]),
            "gross_pnl_usd": float(t["gross_pnl_usd"]),
            "fees_usd": float(t["fees_usd"]),
            "net_pnl_usd": float(t["net_pnl_usd"]),
            "net_pnl_pct": float(t["net_pnl_pct"]),
            "hold_minutes": float(t["hold_minutes"])
        }

    closed_trades_serialized = [clean_trade(t) for t in all_trades[-10:]]

    state = {
        "active_position": active_pos,
        "initial_equity": initial_equity,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "equity_balance": equity_balance,
        "total_trades": len(all_trades),
        "win_rate": win_rate,
        "closed_trades": closed_trades_serialized,
        "last_update": now_str
    }

    # Save JSON state
    try:
        state_file = ROOT / "execution" / "paper_state.json"
        state_file.write_text(json.dumps(state, indent=2))
    except Exception as e:
        log.warning("Failed to save paper state JSON during manual trade: %s", e)

    # Broadcast to websocket
    try:
        # Get latest state features
        state_dict, current_price = await _get_state_from_redis()
        data_source = "redis"
        if state_dict is None:
            state_dict = _mock_state_row()
            current_price = req.price
            data_source = "mock"

        signal_payload = _generate_signal_payload(state_dict, current_price, data_source)

        broadcast_payload = {
            "type": "state_update",
            "timestamp": now_str,
            "signal_data": signal_payload,
            "paper_trading": state
        }

        def json_serial(obj):
            if isinstance(obj, BaseModel):
                return obj.model_dump()
            raise TypeError("Type not serializable")

        await manager.broadcast(json.dumps(broadcast_payload, default=json_serial))
    except Exception as e:
        log.error(f"Failed to broadcast update on manual trade: {e}")

    return {"status": "success", "state": state}


@app.websocket("/api/v1/ws/dashboard")
async def websocket_endpoint(websocket: WebSocket):
    """Real-time dashboard websocket server."""
    await manager.connect(websocket)
    try:
        # Send initial state immediately
        state, current_price = await _get_state_from_redis()
        data_source = "redis"
        if state is None:
            state = _mock_state_row()
            current_price = round(float(np.random.uniform(60_000, 110_000)), 2)
            data_source = "mock"
            
        try:
            signal_payload = _generate_signal_payload(state, current_price, data_source)
        except Exception:
            signal_payload = {}
            
        paper_state = _read_paper_state()
        paper_state["bot_active"] = is_bot_running()
        
        initial_payload = {
            "type": "initial_state",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "signal_data": signal_payload,
            "paper_trading": paper_state
        }
        # We need custom serialization helper for Pydantic models in websocket json
        def json_serial(obj):
            if isinstance(obj, BaseModel):
                return obj.model_dump()
            raise TypeError("Type not serializable")
            
        await websocket.send_text(json.dumps(initial_payload, default=json_serial))
        
        # Keep client connection alive
        while True:
            # We discard client messages but keep the read active to detect disconnects
            _ = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        log.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)
