#!/bin/sh
# FL-DNA demo: Grafana (3000, the interface) + Prometheus (9090) + backend (8501, Flower + /metrics). Ctrl+C stops all three.
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
export FLDNA_RUNTIME="$ROOT/demo/runtime" FLDNA_MONITORING="$ROOT/demo/monitoring" FLDNA_DASHBOARDS="$ROOT/demo/monitoring/grafana/dashboards"
mkdir -p "$FLDNA_RUNTIME/prometheus" "$FLDNA_RUNTIME/grafana/logs"
PIDS=""
if command -v /opt/homebrew/opt/prometheus/bin/prometheus >/dev/null 2>&1; then
  /opt/homebrew/opt/prometheus/bin/prometheus --config.file="$FLDNA_MONITORING/prometheus.yml" \
    --storage.tsdb.path="$FLDNA_RUNTIME/prometheus" --storage.tsdb.retention.time=2d \
    --web.listen-address=127.0.0.1:9090 >"$FLDNA_RUNTIME/prometheus.log" 2>&1 &
  PIDS="$PIDS $!"
fi
if command -v /opt/homebrew/opt/grafana/bin/grafana >/dev/null 2>&1; then
  /opt/homebrew/opt/grafana/bin/grafana server --homepath /opt/homebrew/opt/grafana/share/grafana \
    --config "$FLDNA_MONITORING/grafana.ini" >"$FLDNA_RUNTIME/grafana.log" 2>&1 &
  PIDS="$PIDS $!"
fi
trap 'kill $PIDS 2>/dev/null' EXIT INT TERM
echo "Mở Grafana: http://localhost:3000  (Prometheus: http://localhost:9090)"
PYTHONPATH=demo/_vendor "${PYTHON:-python3}" demo/server.py 8501
