import json
import pandas as pd
from pathlib import Path

MAX_P95_LATENCY_MS = 100.0
MAX_SERVER_ERROR_RATE = 0.01

def analyze_logs():
    path = Path("artifacts/docker_api_logs.log")
    records = []

    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        if (
            record.get("path") == "/predict"
            and record.get("method") == "POST"
        ):
            records.append(record)

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("Нет запросов для анализа")

    metrics = {
        "total_requests": len(df),
        "successful_requests": int((df["status_code"] == 200).sum()),
        "rejected_requests": int((df["status_code"] == 422).sum()),
        "server_errors": int((df["status_code"] >= 500).sum()),
        "server_error_rate": float((df["status_code"] >= 500).mean()),
        "avg_latency_ms": round(df["latency_ms"].mean(), 3),
        "p95_latency_ms": round(df["latency_ms"].quantile(0.95), 3),
        "max_latency_ms": round(df["latency_ms"].max(), 3),
    }

    alerts = []

    if metrics["p95_latency_ms"] > MAX_P95_LATENCY_MS:
        alerts.append("High latency")

    if metrics["server_error_rate"] > MAX_SERVER_ERROR_RATE:
        alerts.append("High server error rate")

    metrics["monitoring_status"] = "ALERT" if alerts else "OK"
    metrics["alerts"] = alerts
    
    for name, value in metrics.items():
        print(f"{name}: {value}")

    Path("artifacts/monitoring_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

if __name__ == "__main__":
    analyze_logs()