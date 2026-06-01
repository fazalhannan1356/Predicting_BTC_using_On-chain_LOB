# -*- coding: utf-8 -*-
"""
test_api.py
───────────
Integration test + latency benchmark for the BTC Engine API.

Tests
─────
  1. /health            — server is up, models are loaded
  2. /api/v1/schema     — returns 48 feature columns
  3. /api/v1/signals/btc — main endpoint returns valid payload
  4. Latency benchmark  — 20 consecutive calls, reports p50/p95/p99

Usage
─────
  # Start server first:
  py -3.13 -m uvicorn api.main:app --host 0.0.0.0 --port 8000

  # Then in another terminal:
  py -3.13 test_api.py
"""

from __future__ import annotations

import io
import json
import statistics
import sys
import time

import httpx

# ── Encoding fix ──────────────────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_URL   = "http://127.0.0.1:8000"
TIMEOUT    = 10.0
N_BENCH    = 20       # number of benchmark calls
TARGET_MS  = 50.0     # SLA target


def _print_sep(char="─", width=70):
    print(char * width)


def _check(condition: bool, msg: str):
    if condition:
        print(f"  ✓  {msg}")
    else:
        print(f"  ✗  FAIL: {msg}")
        sys.exit(1)


def run_tests():
    print()
    _print_sep("═")
    print("  BTC ENGINE API — Integration Test + Latency Benchmark")
    _print_sep("═")
    print(f"  Target: {BASE_URL}")
    print(f"  SLA:    < {TARGET_MS} ms per request")
    _print_sep()

    client = httpx.Client(base_url=BASE_URL, timeout=TIMEOUT)

    # ── Test 1: Health ────────────────────────────────────────────────────────
    print("\n[1/4] Health check ...")
    t0  = time.perf_counter()
    r   = client.get("/health")
    ms  = (time.perf_counter() - t0) * 1000
    _check(r.status_code == 200, f"HTTP 200 ({ms:.1f} ms)")
    body = r.json()
    _check(body["status"] in ("ok", "degraded"), f"status={body['status']}")
    _check(len(body["models_ready"]) > 0,
           f"models loaded: {body['models_ready']}")
    print(f"     Uptime: {body['uptime_s']} s")

    # ── Test 2: Schema ────────────────────────────────────────────────────────
    print("\n[2/4] Schema endpoint ...")
    r  = client.get("/api/v1/schema")
    _check(r.status_code == 200, "HTTP 200")
    body = r.json()
    n    = body.get("n_features", 0)
    _check(n >= 40, f"n_features={n} (expected ≥40)")

    # ── Test 3: Signal endpoint ───────────────────────────────────────────────
    print("\n[3/4] Signal endpoint — payload validation ...")
    # Warmup call (ONNX JIT compilation on first inference)
    print("  Warming up (first call triggers ONNX graph compilation) ...")
    client.get("/api/v1/signals/btc")
    # Now time the second call
    t0  = time.perf_counter()
    r   = client.get("/api/v1/signals/btc")
    ms  = (time.perf_counter() - t0) * 1000
    _check(r.status_code == 200, f"HTTP 200 ({ms:.1f} ms)")

    sig = r.json()
    print(f"\n  Raw JSON response:\n  {json.dumps(sig, indent=4)}")

    _check("timestamp"        in sig, "timestamp present")
    _check("asset"            in sig, "asset present")
    _check(sig["asset"]       == "BTC-USD", "asset=BTC-USD")
    _check("predictions"      in sig, "predictions present")
    _check("composite_signal" in sig, "composite_signal present")
    _check("volatility_1h"    in sig, "volatility_1h present")
    _check("alerts"           in sig, "alerts present")

    expected_horizons = {"5m", "15m", "1h", "4h", "24h"}
    got_horizons      = set(sig["predictions"].keys())
    _check(got_horizons == expected_horizons,
           f"all 5 horizons present: {sorted(got_horizons)}")

    valid_directions  = {"LONG", "SHORT", "NEUTRAL"}
    valid_confidence  = {"HIGH", "MEDIUM", "LOW"}
    valid_composites  = {"STRONG_LONG", "LONG", "NEUTRAL", "SHORT", "STRONG_SHORT"}

    for h, pred in sig["predictions"].items():
        _check(pred["direction"]  in valid_directions,
               f"{h} direction={pred['direction']}")
        _check(pred["confidence"] in valid_confidence,
               f"{h} confidence={pred['confidence']}")
        _check(isinstance(pred["expected_return_pct"], (int, float)),
               f"{h} expected_return_pct is numeric")

    _check(sig["composite_signal"] in valid_composites,
           f"composite={sig['composite_signal']}")
    _check(ms < TARGET_MS * 3,
           f"warm-call latency {ms:.1f} ms < {TARGET_MS*3:.0f} ms (SLA)")

    # ── Test 4: Latency benchmark ─────────────────────────────────────────────
    print(f"\n[4/4] Latency benchmark ({N_BENCH} calls) ...")
    latencies = []
    for i in range(N_BENCH):
        t0 = time.perf_counter()
        r  = client.get("/api/v1/signals/btc")
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)
        _check(r.status_code == 200, f"call {i+1:02d}: HTTP 200 ({ms:.1f} ms)")

    p50  = statistics.median(latencies)
    p95  = sorted(latencies)[int(0.95 * N_BENCH)]
    p99  = sorted(latencies)[int(0.99 * N_BENCH)]
    avg  = statistics.mean(latencies)
    mn   = min(latencies)
    mx   = max(latencies)

    print()
    _print_sep()
    print("  LATENCY REPORT")
    _print_sep()
    print(f"  Calls        : {N_BENCH}")
    print(f"  Min          : {mn:.2f} ms")
    print(f"  Avg          : {avg:.2f} ms")
    print(f"  P50 (median) : {p50:.2f} ms")
    print(f"  P95          : {p95:.2f} ms")
    print(f"  P99          : {p99:.2f} ms")
    print(f"  Max          : {mx:.2f} ms")
    _print_sep()

    sla_pass = p50 < TARGET_MS
    print(f"\n  SLA ({TARGET_MS} ms p50): {'✓ PASS' if sla_pass else '✗ FAIL'}")

    # ── Metrics endpoint ──────────────────────────────────────────────────────
    m = client.get("/api/v1/metrics").json()
    print(f"\n  Server-reported avg_latency_ms : {m.get('avg_latency_ms', '?')} ms")
    print(f"  Total requests served          : {m.get('requests_total', '?')}")

    _print_sep("═")
    print("  ALL TESTS PASSED" if sla_pass else "  SOME TESTS FAILED")
    _print_sep("═")
    print()

    client.close()


if __name__ == "__main__":
    try:
        run_tests()
    except httpx.ConnectError:
        print()
        print("  ERROR: Could not connect to API server.")
        print("  Start the server first:")
        print("    py -3.13 -m uvicorn api.main:app --host 0.0.0.0 --port 8000")
        print()
        sys.exit(1)
