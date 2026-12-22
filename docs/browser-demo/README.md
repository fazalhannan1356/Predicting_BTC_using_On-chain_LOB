# Browser demonstration

A browser-native numerical inference companion that evaluates the original repository's exported 5, 15 and 60 minute LightGBM tree ensembles with 48 standardized input features. It does not ingest market data or reproduce the scaler, GRU, WebSocket or execution backend. No live forecasts or advice.

## Run locally

```bash
python -m http.server 8000 --directory docs/browser-demo
```

Open http://localhost:8000 in a browser. For research and portfolio demonstration only. No financial advice. All processing runs locally; no secrets or credentials are required.
