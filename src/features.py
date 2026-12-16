"""Canonical feature definitions used across the project.

This single source of truth is imported by `model.py`, `network_monitor.py`,
`generate_data.py`, `app.py` and tests to ensure consistent feature order.

Features are real-time compatible and correspond to metrics the collector can
produce without relying on device-specific sensors.
"""
FEATURE_COLS = [
    # network performance
    "latency_ms",
    "packet_loss_pct",
    # rates derived from counter deltas (per-second)
    "packets_sent_rate",
    "packets_recv_rate",
    "bytes_sent_rate",
    "bytes_recv_rate",
    # throughput in Mbps (may be redundant with bytes_rate, but kept for clarity)
    "throughput_tx_mbps",
    "throughput_rx_mbps",
]

# CSV columns for realtime file: timestamp, active_interface, features..., prediction, anomaly_score, severity
REALTIME_COLUMNS = ["timestamp", "active_interface"] + FEATURE_COLS + ["prediction", "anomaly_score", "severity"]
