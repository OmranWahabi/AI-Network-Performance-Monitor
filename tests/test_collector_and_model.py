import os
from pathlib import Path
import tempfile
import pandas as pd

def test_realtime_header_exists():
    p = Path("data") / "realtime" / "network_metrics_realtime.csv"
    # ensure directory exists for test
    p.parent.mkdir(parents=True, exist_ok=True)
    # run collector sample function in isolation
    from src.network_monitor import sample_once, choose_active_interface
    iface = choose_active_interface()
    # If no interface, skip
    if iface is None:
        return
    row, prev = sample_once(iface, None, host=None)
    assert isinstance(row, dict)
    # expected keys (collector raw sample)
    keys = [
        "timestamp",
        "active_interface",
        "latency_ms",
        "packet_loss_pct",
        "packets_sent",
        "packets_recv",
        "bytes_sent",
        "bytes_recv",
        "throughput_tx_mbps",
        "throughput_rx_mbps",
    ]
    for k in keys:
        assert k in row


def test_model_load_and_predict():
    from src.model import load_model, load_feature_medians, predict_from_features, validate_model_features
    from src.features import FEATURE_COLS
    clf = load_model()
    if clf is None:
        # skip if model not trained
        return
    # validate model features match expected canonical features
    ok, model_feats = validate_model_features(clf)
    assert ok, f"Model feature schema mismatch: {model_feats} != {FEATURE_COLS}"
    med = load_feature_medians()
    # build a fake feature dict using medians
    feat = {f: med.get(f, 0.0) for f in FEATURE_COLS}
    pa, score = predict_from_features(feat, clf=clf, medians=med)
    assert pa in (0, 1)
    assert isinstance(score, float)


def test_collector_writes_schema(tmp_path):
    from src.network_monitor import run_collector, OUTPUT_FILE
    # run a single sample write by calling sample_once and writing to a temp file using the collector's logic
    from src.network_monitor import sample_once, choose_active_interface
    iface = choose_active_interface()
    if iface is None:
        return
    row, prev = sample_once(iface, None, host=None)
    # write to temp CSV using canonical columns
    tempf = tmp_path / "realtime.csv"
    from src.network_monitor import CANONICAL_COLUMNS
    from src.features import FEATURE_COLS as MODEL_FEATURE_COLS
    CANONICAL = CANONICAL_COLUMNS
    import csv
    with tempf.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CANONICAL)
        w.writeheader()
        # construct out_row same as collector does
        out_row = {k: None for k in CANONICAL}
        out_row["timestamp"] = row.get("timestamp")
        out_row["active_interface"] = row.get("active_interface")
        for fkey in MODEL_FEATURE_COLS:
            out_row[fkey] = row.get(fkey)
        w.writerow(out_row)

    # Read back and validate
    import pandas as pd
    df = pd.read_csv(tempf)
    assert list(df.columns) == CANONICAL
    # ensure each row has same number of fields (pandas will parse correctly)
    assert df.shape[1] == len(CANONICAL)


def test_calibration_creates_baseline(tmp_path):
    from src.network_monitor import run_calibrate, choose_active_interface
    iface = choose_active_interface()
    if iface is None:
        return

    # run a short calibration (5s) to produce a baseline
    run_calibrate(host=None, duration=5, interval=1, iface_prefer=iface, force=True)

    p = Path("models") / "baseline.json"
    assert p.exists()
    import json
    with open(p, "r", encoding="utf-8") as f:
        b = json.load(f)

    assert "timestamp" in b
    assert "features" in b
    # check that at least one canonical feature has stats
    from src.features import FEATURE_COLS
    found = any(f in b["features"] for f in FEATURE_COLS)
    assert found
