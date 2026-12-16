from src.network_monitor import (
    determine_severity,
    baseline_indicates_real_anomaly,
)
from src.features import FEATURE_COLS


def make_baseline():
    # Construct a synthetic baseline consistent with training normals
    base = {
        "features": {}
    }

    for f in FEATURE_COLS + ["latency_ms", "packet_loss_pct"]:
        # reasonable training-normal values
        if f in {"packets_sent_rate", "packets_recv_rate"}:
            p50 = 50.0
            p25 = 40.0
            p95 = 100.0
        elif f in {"bytes_sent_rate", "bytes_recv_rate"}:
            p50 = 50000.0
            p25 = 40000.0
            p95 = 200000.0
        elif f in {"throughput_tx_mbps", "throughput_rx_mbps"}:
            p50 = 0.4
            p25 = 0.2
            p95 = 2.0
        elif f == "latency_ms":
            p50 = 20.0
            p25 = 10.0
            p95 = 100.0
        elif f == "packet_loss_pct":
            p50 = 0.0
            p25 = 0.0
            p95 = 1.0
        else:
            p50 = 0.0
            p25 = 0.0
            p95 = 1.0

        base["features"][f] = {
            "p25": p25,
            "p50": p50,
            "p75": (p50 + p95) / 2.0,
            "p95": p95,
        }

    return base


def test_low_traffic_wifi_not_critical():
    baseline = make_baseline()

    features = {
        "latency_ms": 10.0,
        "packet_loss_pct": 0.0,
        "packets_sent_rate": 8.0,
        "packets_recv_rate": 8.0,
        "bytes_sent_rate": 4000.0,
        "bytes_recv_rate": 1500.0,
        "throughput_tx_mbps": 0.03,
        "throughput_rx_mbps": 0.01,
    }

    severity, _, reason = determine_severity(
        anomaly_score=0.12,
        prediction=1,
        model_config=None,
        consecutive_count=0,
        features=features,
        baseline=baseline,
    )

    assert severity != "CRITICAL", f"Low-traffic wifi should not be CRITICAL (reason={reason})"


def test_dataset_like_normal():
    baseline = make_baseline()

    features = {
        "latency_ms": 20.0,
        "packet_loss_pct": 1.2,
        "packets_sent_rate": 50.0,
        "packets_recv_rate": 52.0,
        "bytes_sent_rate": 50000.0,
        "bytes_recv_rate": 51000.0,
        "throughput_tx_mbps": 0.4,
        "throughput_rx_mbps": 0.41,
    }

    severity, _, _ = determine_severity(
        anomaly_score=-0.01,
        prediction=0,
        model_config=None,
        consecutive_count=0,
        features=features,
        baseline=baseline,
    )

    assert severity == "NORMAL"


def test_high_latency_triggers_warning_or_critical():
    baseline = make_baseline()

    features = {
        "latency_ms": 200.0,
        "packet_loss_pct": 1.2,
        "packets_sent_rate": 50.0,
        "packets_recv_rate": 52.0,
        "bytes_sent_rate": 50000.0,
        "bytes_recv_rate": 51000.0,
        "throughput_tx_mbps": 0.4,
        "throughput_rx_mbps": 0.41,
    }

    severity, _, reason = determine_severity(
        anomaly_score=0.18,
        prediction=1,
        model_config=None,
        consecutive_count=0,
        features=features,
        baseline=baseline,
    )

    assert severity in ("WARNING", "CRITICAL"), f"High latency should be at least WARNING (reason={reason})"


def test_high_packet_loss_is_critical():
    baseline = make_baseline()

    features = {
        "latency_ms": 50.0,
        "packet_loss_pct": 20.0,
        "packets_sent_rate": 20.0,
        "packets_recv_rate": 20.0,
        "bytes_sent_rate": 20000.0,
        "bytes_recv_rate": 15000.0,
        "throughput_tx_mbps": 0.1,
        "throughput_rx_mbps": 0.05,
    }

    severity, _, reason = determine_severity(
        anomaly_score=0.25,
        prediction=1,
        model_config=None,
        consecutive_count=0,
        features=features,
        baseline=baseline,
    )

    assert severity == "CRITICAL", f"High packet loss should be CRITICAL (reason={reason})"


def test_high_traffic_spike_triggers_alert():
    baseline = make_baseline()

    features = {
        "latency_ms": 30.0,
        "packet_loss_pct": 0.0,
        "packets_sent_rate": 700.0,
        "packets_recv_rate": 700.0,
        "bytes_sent_rate": 800000.0,
        "bytes_recv_rate": 800000.0,
        "throughput_tx_mbps": 6.4,
        "throughput_rx_mbps": 6.4,
    }

    severity, _, reason = determine_severity(
        anomaly_score=0.5,
        prediction=1,
        model_config=None,
        consecutive_count=0,
        features=features,
        baseline=baseline,
    )

    assert severity in ("WARNING", "CRITICAL"), f"Traffic spike should trigger WARNING/CRITICAL (reason={reason})"
