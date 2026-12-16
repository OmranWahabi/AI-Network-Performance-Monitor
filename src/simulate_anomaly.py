"""Simulate anomaly events by appending rows to the realtime CSV.

This uses the canonical REALTIME_COLUMNS from src.features and writes
synthetic rows to the same realtime CSV used by the collector so the
Streamlit dashboard can display them.

Usage:
    python src/simulate_anomaly.py --duration 60 --interval 5 --mode burst
"""
import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
import random

from src.features import FEATURE_COLS, REALTIME_COLUMNS
from src.model import load_model, load_feature_medians, load_model_config
from src.network_monitor import run_model_inference, determine_severity, explain_deviations
import sys
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "realtime" / "network_metrics_realtime.csv"


def build_row(base_ts, iface="Wi-Fi", anomaly_type=None):
    # produce a base normal row with small random values
    row = {k: None for k in REALTIME_COLUMNS}
    row["timestamp"] = base_ts.isoformat()
    row["active_interface"] = iface
    # normal behavior
    row["latency_ms"] = float(random.uniform(10, 40))
    row["packet_loss_pct"] = float(random.uniform(0.0, 0.5))
    row["packets_sent_rate"] = float(random.uniform(20, 80))
    row["packets_recv_rate"] = float(random.uniform(20, 90))
    row["bytes_sent_rate"] = float(random.uniform(10_000, 80_000))
    row["bytes_recv_rate"] = float(random.uniform(10_000, 90_000))
    row["throughput_tx_mbps"] = (row["bytes_sent_rate"] * 8) / 1_000_000
    row["throughput_rx_mbps"] = (row["bytes_recv_rate"] * 8) / 1_000_000
    row["prediction"] = None
    row["anomaly_score"] = None
    row["severity"] = "NORMAL"

    if anomaly_type == "latency":
        row["latency_ms"] = float(random.uniform(200, 600))
    elif anomaly_type == "loss":
        row["packet_loss_pct"] = float(random.uniform(5.0, 30.0))
    elif anomaly_type == "throughput_down":
        row["throughput_tx_mbps"] = float(random.uniform(0.01, 0.5))
        row["throughput_rx_mbps"] = float(random.uniform(0.01, 0.5))
    elif anomaly_type == "burst":
        row["packets_sent_rate"] = float(random.uniform(500, 2000))
        row["packets_recv_rate"] = float(random.uniform(500, 2000))
        row["bytes_sent_rate"] = float(random.uniform(200_000, 2_000_000))
        row["bytes_recv_rate"] = float(random.uniform(200_000, 2_000_000))
        row["throughput_tx_mbps"] = (row["bytes_sent_rate"] * 8) / 1_000_000
        row["throughput_rx_mbps"] = (row["bytes_recv_rate"] * 8) / 1_000_000
    elif anomaly_type == "combined":
        row["latency_ms"] = float(random.uniform(120, 500))
        row["packet_loss_pct"] = float(random.uniform(1.0, 20.0))
        row["throughput_tx_mbps"] = float(random.uniform(0.01, 2.0))
        row["throughput_rx_mbps"] = float(random.uniform(0.01, 2.0))

    return row


def main(duration=30, interval=5, mode="burst"):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # ensure header exists
    if not OUTPUT.exists():
        with OUTPUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REALTIME_COLUMNS)
            writer.writeheader()

    start = time.time()
    t = 0
    clf = load_model()
    med = None
    try:
        med = load_feature_medians()
    except Exception:
        med = None

    model_cfg = None
    try:
        model_cfg = load_model_config()
    except Exception:
        model_cfg = None

    consecutive = 0
    while time.time() - start < duration:
        ts = datetime.now(timezone.utc)
        # alternate between normal and anomaly depending on mode
        if mode == "burst":
            anomaly = None if (t % 6) < 4 else "burst"
        elif mode == "latency":
            anomaly = None if (t % 6) < 4 else "latency"
        else:
            anomaly = None

        row = build_row(ts, anomaly_type=anomaly)

        # build output mapping like collector
        output_row = {k: None for k in REALTIME_COLUMNS}
        output_row["timestamp"] = row.get("timestamp")
        output_row["active_interface"] = row.get("active_interface")
        for feature in FEATURE_COLS:
            output_row[feature] = row.get(feature)

        # run inference using same helpers
        prediction, anomaly_score = None, None
        if clf is not None:
                prediction, anomaly_score, model_severity = run_model_inference(output_row, clf, med)

            severity, consecutive, reason = determine_severity(anomaly_score, 1 if prediction==1 else 0, model_cfg, consecutive, features={f: output_row.get(f) for f in FEATURE_COLS}, baseline=None)

        output_row["prediction"] = int(prediction) if prediction is not None else None
        output_row["anomaly_score"] = float(anomaly_score) if anomaly_score is not None else None
        output_row["severity"] = severity

        # explain top contributors when anomalous
        if prediction == 1 and model_cfg is not None:
            from src.network_monitor import load_baseline
            contributors = explain_deviations({f: output_row.get(f) for f in FEATURE_COLS}, load_baseline())
            if contributors:
                print("Possible contributing factors:")
                for c in contributors:
                    print(f" - {c}")

        with OUTPUT.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REALTIME_COLUMNS)
            writer.writerow(output_row)

        print(f"Wrote simulated row: anomaly={anomaly} prediction={prediction} score={anomaly_score} severity={severity} ts={ts.isoformat()}")
        time.sleep(interval)
        t += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--mode", type=str, default="burst")
    args = parser.parse_args()
    main(duration=args.duration, interval=args.interval, mode=args.mode)
