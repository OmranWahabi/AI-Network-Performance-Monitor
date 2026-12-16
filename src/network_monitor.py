"""
src/network_monitor.py

Real-time network metrics collector and anomaly detector.

The monitor:

- Detects the active network interface.
- Collects local network counters using psutil.
- Calculates packet and byte rates.
- Optionally measures latency and packet loss using ping.
- Uses the canonical feature list from src.features.
- Loads the trained IsolationForest from src.model.
- Loads training medians and model thresholds.
- Generates anomaly predictions in real time.
- Assigns NORMAL / WARNING / CRITICAL severity.
- Stores realtime observations in data/realtime/.
- Supports baseline calibration.

This project is intended for portfolio/educational use.
Do NOT use with confidential or real customer data without
appropriate security and privacy controls.
"""

# ============================================================
# IMPORTS
# ============================================================

import argparse
import csv
import json
import math
import platform
import re
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ============================================================
# PROJECT IMPORTS
# ============================================================

from src.features import FEATURE_COLS as MODEL_FEATURE_COLS

from src.model import (
    load_model,
    load_feature_medians,
    load_model_config,
    predict_from_features,
)

# ============================================================
# PATHS
# ============================================================

DATA_DIR = ROOT / "data"

REALTIME_DIR = DATA_DIR / "realtime"

OUTPUT_FILE = REALTIME_DIR / "realtime_metrics.csv"

MODEL_DIR = ROOT / "models"

BASELINE_PATH = MODEL_DIR / "baseline.json"
CALIBRATION_FILE = DATA_DIR / "calibration_normal.csv"

# ============================================================
# CANONICAL REALTIME CSV COLUMNS
# ============================================================

CANONICAL_COLUMNS = [
    "timestamp",
    "active_interface",
    "host",
    *MODEL_FEATURE_COLS,
    "prediction",
    "anomaly_score",
    "severity",
    "reason",
]

# ============================================================
# UTILITY FUNCTIONS
# ============================================================


def is_missing(value):
    """
    Return True when a value is None or NaN.
    """

    if value is None:
        return True

    try:
        return not math.isfinite(float(value))

    except (TypeError, ValueError):
        return False


def safe_float(value, default=None):
    """
    Convert a value to float safely.
    """

    if value is None:
        return default

    try:
        value = float(value)

        if not math.isfinite(value):
            return default

        return value

    except (TypeError, ValueError):
        return default


# ============================================================
# NETWORK INTERFACE
# ============================================================


def choose_active_interface(prefer=None):
    """
    Choose an active network interface.

    Parameters
    ----------
    prefer : str or None
        Optional preferred interface name.

    Returns
    -------
    str or None
        Selected interface.
    """

    counters = psutil.net_io_counters(
        pernic=True
    )

    stats = psutil.net_if_stats()

    # --------------------------------------------------------
    # Explicit preference
    # --------------------------------------------------------

    if prefer:

        if prefer in counters:

            if prefer in stats:

                if stats[prefer].isup:
                    return prefer

            else:
                return prefer

    # --------------------------------------------------------
    # Prefer interfaces that are UP
    # --------------------------------------------------------

    candidates = []

    for interface_name, interface_stats in stats.items():

        if not interface_stats.isup:
            continue

        lowered = interface_name.lower()

        if lowered in {
            "lo",
            "loopback",
        }:
            continue

        if interface_name in counters:
            candidates.append(interface_name)

    if candidates:
        return candidates[0]

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    for interface_name in counters:

        lowered = interface_name.lower()

        if lowered not in {
            "lo",
            "loopback",
        }:
            return interface_name

    return None


# ============================================================
# CSV INITIALIZATION
# ============================================================


def validate_or_create_csv(path):
    """
    Create realtime CSV if it does not exist.

    If it exists, verify that its header matches the
    canonical schema.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not path.exists():

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CANONICAL_COLUMNS,
            )

            writer.writeheader()

        return

    try:

        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            reader = csv.reader(file)

            existing_header = next(
                reader,
                [],
            )

        if existing_header != CANONICAL_COLUMNS:

            print(
                "WARNING: Existing realtime CSV "
                "schema does not match the current "
                "canonical schema."
            )

            print(
                f"Expected: {CANONICAL_COLUMNS}"
            )

            print(
                f"Found:    {existing_header}"
            )

            timestamp = datetime.now(
                timezone.utc
            ).strftime(
                "%Y%m%d_%H%M%S"
            )

            backup_path = path.with_name(
                f"{path.stem}_schema_backup_{timestamp}{path.suffix}"
            )

            try:
                path.replace(backup_path)
                print(
                    f"Backed up mismatched CSV to: {backup_path}"
                )
            except Exception as error:
                print(
                    "WARNING: Could not back up mismatched CSV: "
                    f"{type(error).__name__}: {error}"
                )

            with path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=CANONICAL_COLUMNS,
                )

                writer.writeheader()

    except Exception as error:

        print(
            "WARNING: Could not validate realtime CSV: "
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# PING PARSER
# ============================================================


def parse_ping_output(output, system):
    """
    Parse ping output.

    Returns
    -------
    latency_ms : float
    packet_loss_pct : float
    """

    if isinstance(output, bytes):

        text = output.decode(
            errors="ignore"
        )

    else:

        text = str(output)

    latency = float("nan")
    loss = float("nan")

    try:

        # ----------------------------------------------------
        # Windows
        # ----------------------------------------------------

        if system == "Windows":

            match = re.search(
                r"(?:time|tiempo)"
                r"[=<]\s*"
                r"(\d+(?:\.\d+)?)"
                r"\s*ms",
                text,
                re.IGNORECASE,
            )

            if match:

                latency = float(
                    match.group(1)
                )

            match_average = re.search(
                r"Average\s*=\s*"
                r"(\d+(?:\.\d+)?)"
                r"\s*ms",
                text,
                re.IGNORECASE,
            )

            if match_average:

                latency = float(
                    match_average.group(1)
                )

            match_media = re.search(
                r"Media\s*=\s*"
                r"(\d+(?:\.\d+)?)"
                r"\s*ms",
                text,
                re.IGNORECASE,
            )

            if match_media:

                latency = float(
                    match_media.group(1)
                )

            loss_match = re.search(
                r"\((\d+(?:\.\d+)?)%\s*"
                r"(?:loss|p[ée]rdida)",
                text,
                re.IGNORECASE,
            )

            if loss_match:

                loss = float(
                    loss_match.group(1)
                )

        # ----------------------------------------------------
        # Linux / macOS
        # ----------------------------------------------------

        else:

            match = re.search(
                r"time[=<]"
                r"\s*(\d+(?:\.\d+)?)"
                r"\s*ms",
                text,
                re.IGNORECASE,
            )

            if match:

                latency = float(
                    match.group(1)
                )

            loss_match = re.search(
                r"(\d+(?:\.\d+)?)%"
                r"\s*packet loss",
                text,
                re.IGNORECASE,
            )

            if loss_match:

                loss = float(
                    loss_match.group(1)
                )

    except Exception:
        pass

    return latency, loss


# ============================================================
# PING HOST
# ============================================================


def ping_host(host, timeout=2):
    """
    Ping one host.

    Returns
    -------
    latency_ms : float
    packet_loss_pct : float
    """

    system = platform.system()

    if system == "Windows":

        command = [
            "ping",
            "-n",
            "1",
            "-w",
            str(int(timeout * 1000)),
            host,
        ]

    else:

        command = [
            "ping",
            "-c",
            "1",
            "-W",
            str(int(timeout)),
            host,
        ]

    try:

        process = subprocess.run(
            command,
            capture_output=True,
            timeout=timeout + 1,
        )

        output = (
            process.stdout
            + process.stderr
        )

        latency, parsed_loss = parse_ping_output(
            output,
            system,
        )

        if process.returncode == 0:
            packet_loss = 0.0
        else:
            packet_loss = 100.0

        if not math.isnan(parsed_loss):
            packet_loss = parsed_loss

        return latency, packet_loss

    except Exception:

        return (
            float("nan"),
            100.0,
        )


# ============================================================
# SAMPLE NETWORK COUNTERS
# ============================================================


def sample_once(
    active_iface,
    prev_counters,
    host=None,
    timeout=2,
):
    """
    Collect one network sample.

    Returns
    -------
    row : dict or None
    previous_state : dict
    """

    timestamp = datetime.now(
        timezone.utc
    )

    counters = psutil.net_io_counters(
        pernic=True
    )

    info = counters.get(
        active_iface
    )

    if info is None:
        return None, counters

    bytes_sent = info.bytes_sent
    bytes_recv = info.bytes_recv

    packets_sent = getattr(
        info,
        "packets_sent",
        math.nan,
    )

    packets_recv = getattr(
        info,
        "packets_recv",
        math.nan,
    )

    errors_in = getattr(
        info,
        "errin",
        math.nan,
    )

    errors_out = getattr(
        info,
        "errout",
        math.nan,
    )

    drop_in = getattr(
        info,
        "dropin",
        math.nan,
    )

    drop_out = getattr(
        info,
        "dropout",
        math.nan,
    )

    # --------------------------------------------------------
    # Ping
    # --------------------------------------------------------

    latency_ms = math.nan
    packet_loss_pct = math.nan

    if host:

        latency_ms, packet_loss_pct = ping_host(
            host,
            timeout=timeout,
        )

    # --------------------------------------------------------
    # Base row
    # --------------------------------------------------------

    row = {
        "timestamp": timestamp.isoformat(),
        "active_interface": active_iface,

        "latency_ms": latency_ms,
        "packet_loss_pct": packet_loss_pct,

        "packets_sent": packets_sent,
        "packets_recv": packets_recv,

        "bytes_sent": bytes_sent,
        "bytes_recv": bytes_recv,

        "throughput_tx_mbps": math.nan,
        "throughput_rx_mbps": math.nan,

        "errors_in": errors_in,
        "errors_out": errors_out,

        "drop_in": drop_in,
        "drop_out": drop_out,
    }

    # --------------------------------------------------------
    # Throughput
    # --------------------------------------------------------

    if (
        prev_counters is not None
        and active_iface in prev_counters
    ):

        previous = prev_counters[
            active_iface
        ]

        interval = max(
            0.001,
            (
                timestamp
                - previous["ts"]
            ).total_seconds(),
        )

        tx_diff = (
            bytes_sent
            - previous["bytes_sent"]
        )

        rx_diff = (
            bytes_recv
            - previous["bytes_recv"]
        )

        if tx_diff >= 0:

            row[
                "throughput_tx_mbps"
            ] = (
                tx_diff * 8
            ) / (
                interval * 1_000_000
            )

        if rx_diff >= 0:

            row[
                "throughput_rx_mbps"
            ] = (
                rx_diff * 8
            ) / (
                interval * 1_000_000
            )

    # --------------------------------------------------------
    # State for next sample
    # --------------------------------------------------------

    previous_state = {
        active_iface: {
            "ts": timestamp,

            "bytes_sent": bytes_sent,
            "bytes_recv": bytes_recv,

            "packets_sent": packets_sent,
            "packets_recv": packets_recv,
        }
    }

    return (
        row,
        previous_state,
    )


# ============================================================
# CALCULATE DERIVED RATES
# ============================================================


def calculate_rates(
    row,
    prev_counters,
    active_iface,
):
    """
    Calculate packet and byte rates.
    """

    rates = {
        "packets_sent_rate": None,
        "packets_recv_rate": None,
        "bytes_sent_rate": None,
        "bytes_recv_rate": None,
    }

    if (
        prev_counters is None
        or active_iface not in prev_counters
    ):
        return rates

    previous = prev_counters[
        active_iface
    ]

    try:

        current_timestamp = datetime.fromisoformat(
            row["timestamp"]
        )

        interval = max(
            0.001,
            (
                current_timestamp
                - previous["ts"]
            ).total_seconds(),
        )

        # ----------------------------------------------------
        # Packets sent
        # ----------------------------------------------------

        current = safe_float(
            row.get("packets_sent")
        )

        previous_value = safe_float(
            previous.get("packets_sent")
        )

        if (
            current is not None
            and previous_value is not None
        ):

            delta = (
                current
                - previous_value
            )

            if delta >= 0:

                rates[
                    "packets_sent_rate"
                ] = delta / interval

        # ----------------------------------------------------
        # Packets received
        # ----------------------------------------------------

        current = safe_float(
            row.get("packets_recv")
        )

        previous_value = safe_float(
            previous.get("packets_recv")
        )

        if (
            current is not None
            and previous_value is not None
        ):

            delta = (
                current
                - previous_value
            )

            if delta >= 0:

                rates[
                    "packets_recv_rate"
                ] = delta / interval

        # ----------------------------------------------------
        # Bytes sent
        # ----------------------------------------------------

        current = safe_float(
            row.get("bytes_sent")
        )

        previous_value = safe_float(
            previous.get("bytes_sent")
        )

        if (
            current is not None
            and previous_value is not None
        ):

            delta = (
                current
                - previous_value
            )

            if delta >= 0:

                rates[
                    "bytes_sent_rate"
                ] = delta / interval

        # ----------------------------------------------------
        # Bytes received
        # ----------------------------------------------------

        current = safe_float(
            row.get("bytes_recv")
        )

        previous_value = safe_float(
            previous.get("bytes_recv")
        )

        if (
            current is not None
            and previous_value is not None
        ):

            delta = (
                current
                - previous_value
            )

            if delta >= 0:

                rates[
                    "bytes_recv_rate"
                ] = delta / interval

    except Exception:

        return {
            "packets_sent_rate": None,
            "packets_recv_rate": None,
            "bytes_sent_rate": None,
            "bytes_recv_rate": None,
        }

    return rates


# ============================================================
# BUILD MODEL FEATURES
# ============================================================


def build_model_features(
    row,
    rates,
):
    """
    Build the exact canonical feature dictionary.
    """

    features = {}

    for feature in MODEL_FEATURE_COLS:

        if feature in rates:

            value = rates[
                feature
            ]

        else:

            value = row.get(
                feature
            )

        if isinstance(
            value,
            (list, tuple, dict),
        ):

            value = None

        features[
            feature
        ] = value

    return features


def _resolve_thresholds(model_config):
    """
    Normalize severity thresholds from model_config.

    Falls back to a safe conservative configuration when the
    config is missing or malformed.
    """

    fallback = {
        "normal": 0.0,
        "warning": 0.0,
        "critical": 0.10,
    }

    if not isinstance(model_config, dict):
        return fallback

    raw_thresholds = model_config.get(
        "thresholds",
        {},
    )

    if not isinstance(raw_thresholds, dict):
        return fallback

    warning = safe_float(
        raw_thresholds.get("warning"),
        default=fallback["warning"],
    )

    critical = safe_float(
        raw_thresholds.get("critical"),
        default=fallback["critical"],
    )

    normal = safe_float(
        raw_thresholds.get("normal"),
        default=warning,
    )

    if critical <= warning:

        critical = warning + max(
            abs(warning) * 0.25,
            0.01,
        )

    return {
        "normal": normal,
        "warning": warning,
        "critical": critical,
    }


def _reference_scale_for_feature(
    feature,
    baseline_stats,
    medians=None,
):
    """
    Return a stable scale for baseline comparisons.

    Uses the baseline spread when it is meaningful and falls
    back to the training median magnitude when the baseline
    is degenerate or near-zero.
    """

    candidates = []

    p50 = safe_float(
        baseline_stats.get("p50")
    )

    p25 = safe_float(
        baseline_stats.get("p25")
    )

    p75 = safe_float(
        baseline_stats.get("p75")
    )

    p95 = safe_float(
        baseline_stats.get("p95")
    )

    for value in (p50, p25, p75, p95):
        if value is not None:
            candidates.append(abs(value))

    if p25 is not None and p75 is not None:
        candidates.append(abs(p75 - p25))

    if p95 is not None and p50 is not None:
        candidates.append(abs(p95 - p50))

    baseline_scale = max(
        (
            candidate
            for candidate in candidates
            if candidate is not None
        ),
        default=0.0,
    )

    if baseline_scale > 1e-6:
        return baseline_scale

    if medians is not None:

        median_value = safe_float(
            medians.get(feature)
        )

        if median_value is not None:

            median_scale = abs(median_value)

            if median_scale > 1e-6:
                return median_scale

    return None


def _validate_model_config(model_config):
    """
    Validate the runtime model configuration.

    Returns a tuple of (is_valid, warnings).
    """

    warnings = []

    if not isinstance(model_config, dict):
        return False, ["Model config is not a dictionary."]

    feature_cols = model_config.get("feature_cols")

    if feature_cols != MODEL_FEATURE_COLS:
        warnings.append(
            "feature_cols does not match the canonical 8-feature schema."
        )

    score_definition = model_config.get("score_definition")

    if score_definition != "anomaly_score = -IsolationForest.decision_function":
        warnings.append(
            "score_definition does not match the expected anomaly score convention."
        )

    thresholds = model_config.get("thresholds")

    if not isinstance(thresholds, dict):
        warnings.append("thresholds is missing or malformed.")
    else:
        warning = safe_float(
            thresholds.get("warning"),
            default=None,
        )

        critical = safe_float(
            thresholds.get("critical"),
            default=None,
        )

        if warning is None or critical is None:
            warnings.append("threshold values are missing or non-finite.")
        elif critical <= warning:
            warnings.append("critical threshold must be greater than warning threshold.")

    return len(warnings) == 0, warnings


# ============================================================
# MODEL INFERENCE
# ============================================================


def run_model_inference(
    features,
    clf,
    medians,
):
    """
    Run anomaly detection using the trained Isolation Forest.

    Returns
    -------
    prediction : int or None
    anomaly_score : float or None
    model_severity : str or None
    """

    if clf is None:

        return (
            None,
            None,
            None,
        )

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    feature_values = {}

    for feature in MODEL_FEATURE_COLS:

        value = features.get(
            feature
        )

        # ----------------------------------------------------
        # Missing value
        # ----------------------------------------------------

        if is_missing(value):

            if (
                medians is not None
                and feature in medians
            ):

                value = medians[
                    feature
                ]

            else:

                value = 0.0

        # ----------------------------------------------------
        # Convert to float
        # ----------------------------------------------------

        value = safe_float(
            value,
            default=None,
        )

        if value is None:

            if (
                medians is not None
                and feature in medians
            ):

                value = float(
                    medians[feature]
                )

            else:

                value = 0.0

        feature_values[
            feature
        ] = value

    # --------------------------------------------------------
    # Model inference
    # --------------------------------------------------------

    try:

        result = predict_from_features(
            feature_values,
            clf=clf,
            medians=medians,
        )

        if result is None:

            print(
                "MODEL INFERENCE ERROR: "
                "predict_from_features returned None"
            )

            return (
                None,
                None,
                None,
            )

        if not isinstance(
            result,
            tuple,
        ):

            print(
                "MODEL INFERENCE ERROR: "
                f"Unexpected return type: "
                f"{type(result).__name__}"
            )

            return (
                None,
                None,
                None,
            )

        # ----------------------------------------------------
        # Current src.model:
        #
        # prediction,
        # anomaly_score,
        # severity
        # ----------------------------------------------------

        if len(result) >= 3:

            prediction = result[0]
            anomaly_score = result[1]
            model_severity = result[2]

        elif len(result) == 2:

            prediction = result[0]
            anomaly_score = result[1]
            model_severity = None

        else:

            print(
                "MODEL INFERENCE ERROR: "
                "Unexpected number of return values: "
                f"{len(result)}"
            )

            return (
                None,
                None,
                None,
            )

        # ----------------------------------------------------
        # Normalize score
        # ----------------------------------------------------

        if anomaly_score is not None:
            anomaly_score = float(anomaly_score)

        # IMPORTANT: Do not use IsolationForest.predict() for the
        # operational binary decision. `predict()` applies the model's
        # training contamination directly, which caused real Wi-Fi
        # traffic to be classified as anomalous when the synthetic
        # training distribution did not match the real interface.
        # Use the thresholds calibrated on NORMAL validation traffic.
        config = load_model_config() or {}
        thresholds = config.get("thresholds", {})
        warning_threshold = thresholds.get("warning")

        if anomaly_score is not None and warning_threshold is not None:
            try:
                prediction = int(anomaly_score >= float(warning_threshold))
            except (TypeError, ValueError):
                prediction = 0

        if prediction is not None:
            prediction = int(prediction)

        return (
            prediction,
            anomaly_score,
            model_severity,
        )

    except Exception as error:

        print(
            "MODEL INFERENCE ERROR: "
            f"{type(error).__name__}: {error}"
        )

        return (
            None,
            None,
            None,
        )


# ============================================================
# SEVERITY
# ============================================================


def determine_severity(
    anomaly_score,
    prediction,
    model_config,
    consecutive_count,
    features=None,
    baseline=None,
    medians=None,
):
    """
    Determine anomaly severity.

    NORMAL
        No anomaly detected.

    WARNING
        Suspicious ML score or isolated anomaly.

    CRITICAL
        Strong operational evidence OR persistent anomaly.

    Returns
    -------
    severity : str
    updated_consecutive_count : int
    reason : str
    """

    # --------------------------------------------------------
    # No prediction available
    # --------------------------------------------------------

    if prediction is None:

        return (
            "NORMAL",
            0,
            "NORMAL_BASELINE",
        )

    # --------------------------------------------------------
    # Load thresholds
    # --------------------------------------------------------

    thresholds = _resolve_thresholds(
        model_config
    )

    warning_threshold = thresholds[
        "warning"
    ]

    critical_threshold = thresholds[
        "critical"
    ]

    score = safe_float(
        anomaly_score
    )

    # --------------------------------------------------------
    # Update anomaly persistence
    # --------------------------------------------------------

    if prediction == 1:

        consecutive_count += 1

    else:

        consecutive_count = 0

    # --------------------------------------------------------
    # Baseline analysis
    # --------------------------------------------------------

    try:

        (
            baseline_flag,
            reasons,
        ) = baseline_indicates_real_anomaly(
            features or {},
            baseline,
            medians=medians,
        )

    except Exception:

        baseline_flag = False
        reasons = []

    # --------------------------------------------------------
    # Strong operational reasons
    # --------------------------------------------------------

    strong_reasons = {
        "HIGH_PACKET_LOSS",
        "HIGH_LATENCY",
        "MULTI_FEATURE_DEVIATION",
        "TRAFFIC_SPIKE",
    }

    for reason in reasons:

        if reason in strong_reasons:

            return (
                "CRITICAL",
                consecutive_count,
                reason,
            )

    # --------------------------------------------------------
    # Low traffic
    # --------------------------------------------------------

    low_traffic = (
        "LOW_TRAFFIC_CONTEXT"
        in reasons
    )

    # --------------------------------------------------------
    # No valid score
    # --------------------------------------------------------

    if score is None:

        if prediction == 1:

            if consecutive_count >= 3:

                return (
                    "CRITICAL",
                    consecutive_count,
                    "PERSISTENT_ANOMALY",
                )

            return (
                "WARNING",
                consecutive_count,
                "ML_ANOMALY_NOT_PERSISTENT",
            )

        return (
            "NORMAL",
            0,
            "NORMAL_BASELINE",
        )

    # ========================================================
    # IMPORTANT:
    #
    # A high ML score alone does NOT immediately mean CRITICAL.
    #
    # We require:
    #
    # 1. Strong operational evidence
    # OR
    # 2. Three consecutive anomalous samples
    #
    # This prevents a statistically unusual but harmless
    # network state from being reported as CRITICAL.
    # ========================================================

    if prediction == 1:

        # ----------------------------------------------------
        # Persistent anomaly
        # ----------------------------------------------------

        if consecutive_count >= 3:

            return (
                "CRITICAL",
                consecutive_count,
                "PERSISTENT_ANOMALY",
            )

        # ----------------------------------------------------
        # Critical score but low traffic:
        # downgrade to WARNING
        # ----------------------------------------------------

        if (
            score >= critical_threshold
            and low_traffic
        ):

            return (
                "WARNING",
                consecutive_count,
                "LOW_TRAFFIC_CONTEXT",
            )

        # ----------------------------------------------------
        # Critical score without persistence:
        # WARNING, not CRITICAL.
        # ----------------------------------------------------

        if score >= critical_threshold:

            return (
                "WARNING",
                consecutive_count,
                "SCORE_CRITICAL_PENDING_CONFIRMATION",
            )

        # ----------------------------------------------------
        # Warning score
        # ----------------------------------------------------

        if score >= warning_threshold:

            return (
                "WARNING",
                consecutive_count,
                "SCORE_WARNING",
            )

        # ----------------------------------------------------
        # ML anomaly below configured threshold
        # ----------------------------------------------------

        if low_traffic:

            return (
                "WARNING",
                consecutive_count,
                "LOW_TRAFFIC_CONTEXT",
            )

        return (
            "WARNING",
            consecutive_count,
            "ML_ANOMALY_NOT_PERSISTENT",
        )

    # --------------------------------------------------------
    # Normal prediction
    # --------------------------------------------------------

    return (
        "NORMAL",
        0,
        "NORMAL_BASELINE",
    )


# ============================================================
# BASELINE
# ============================================================


def load_baseline(path=None):
    """
    Load optional network baseline.
    """

    path = (
        BASELINE_PATH
        if path is None
        else Path(path)
    )

    if not path.exists():

        return None

    try:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    except Exception:

        return None


# ============================================================
# BASELINE DEVIATION EXPLANATION
# ============================================================


def explain_deviations(
    current_features,
    baseline,
    top_n=2,
    medians=None,
):
    """
    Compare current values with baseline p50.

    Returns the top deviating features.
    """

    if (
        baseline is None
        or "features" not in baseline
    ):

        return []

    features_info = baseline[
        "features"
    ]

    deviations = []

    for feature, current in (
        current_features.items()
    ):

        if feature not in features_info:
            continue

        current = safe_float(
            current
        )

        if current is None:
            continue

        try:

            stats = features_info[
                feature
            ]

            reference_scale = _reference_scale_for_feature(
                feature,
                stats,
                medians=medians,
            )

            if reference_scale is None:
                continue

            center = safe_float(
                stats.get("p50")
            )

            if center is None:
                center = 0.0

            score = (
                current
                - center
            ) / reference_scale

            deviations.append(
                (
                    feature,
                    score,
                )
            )

        except Exception:

            continue

    deviations.sort(
        key=lambda item: abs(
            item[1]
        ),
        reverse=True,
    )

    return [
        f"{feature} ({score:+.2f}x baseline scale)"
        for feature, score in deviations[
            :top_n
        ]
    ]


# ============================================================
# BASELINE ANOMALY DETECTION
# ============================================================


def baseline_indicates_real_anomaly(
    current_features,
    baseline,
    medians=None,
):
    """
    Evaluate the current observation against the baseline.

    Returns
    -------
    tuple
        (flag, reasons)

    flag=True indicates a strong operational anomaly.
    """

    reasons = []

    if (
        baseline is None
        or "features" not in baseline
    ):

        return (
            False,
            reasons,
        )

    features_info = baseline[
        "features"
    ]

    def pstat(
        feat,
        key,
    ):

        try:

            return safe_float(
                features_info.get(
                    feat,
                    {},
                ).get(
                    key
                )
            )

        except Exception:

            return None

    # ========================================================
    # 1. HIGH PACKET LOSS
    # ========================================================

    pl = safe_float(
        current_features.get(
            "packet_loss_pct"
        )
    )

    if pl is not None:

        base_pl95 = pstat(
            "packet_loss_pct",
            "p95",
        )

        if pl >= 10.0:

            reasons.append(
                "HIGH_PACKET_LOSS"
            )

        elif (
            base_pl95 is not None
            and pl > max(
                5.0,
                base_pl95 * 1.5,
            )
        ):

            reasons.append(
                "HIGH_PACKET_LOSS"
            )

    # ========================================================
    # 2. HIGH LATENCY
    # ========================================================

    lat = safe_float(
        current_features.get(
            "latency_ms"
        )
    )

    if lat is not None:

        base_lat95 = pstat(
            "latency_ms",
            "p95",
        )

        if lat >= 150.0:

            reasons.append(
                "HIGH_LATENCY"
            )

        elif (
            base_lat95 is not None
            and lat > max(
                100.0,
                base_lat95 * 1.5,
            )
        ):

            reasons.append(
                "HIGH_LATENCY"
            )

    # ========================================================
    # 3. TRAFFIC SPIKE
    # ========================================================

    spike_feats = [
        "throughput_tx_mbps",
        "throughput_rx_mbps",
        "packets_sent_rate",
        "packets_recv_rate",
        "bytes_sent_rate",
        "bytes_recv_rate",
    ]

    spike = False

    for feature in spike_feats:

        current = safe_float(
            current_features.get(
                feature
            )
        )

        base_p95 = pstat(
            feature,
            "p95",
        )

        if current is None:
            continue

        if (
            base_p95 is not None
            and base_p95 > 1e-9
        ):

            if current > base_p95 * 3.0:

                spike = True
                break

        else:

            if (
                feature.startswith(
                    "throughput"
                )
                and current > 1.0
            ):

                spike = True
                break

    if spike:

        reasons.append(
            "TRAFFIC_SPIKE"
        )

    # ========================================================
    # 4. MULTI-FEATURE DEVIATION
    # ========================================================

    severe_count = 0

    check_feats = [
        "packets_sent_rate",
        "packets_recv_rate",
        "bytes_sent_rate",
        "bytes_recv_rate",
        "throughput_tx_mbps",
        "throughput_rx_mbps",
    ]

    for feature in check_feats:

        current = safe_float(
            current_features.get(
                feature
            )
        )

        if current is None:

            continue

        baseline_stats = features_info.get(
            feature,
            {},
        )

        reference_scale = _reference_scale_for_feature(
            feature,
            baseline_stats,
            medians=medians,
        )

        if reference_scale is None:
            continue

        p50 = pstat(
            feature,
            "p50",
        )

        if p50 is None:
            p50 = 0.0

        try:

            relative_deviation = abs(
                (
                    current
                    - p50
                )
                / reference_scale
            )

            if relative_deviation >= 1.0:

                severe_count += 1

        except Exception:

            continue

    if severe_count >= 3:

        reasons.append(
            "MULTI_FEATURE_DEVIATION"
        )

    # ========================================================
    # 5. LOW TRAFFIC CONTEXT
    # ========================================================

    low_count = 0

    low_feats = [
        "packets_sent_rate",
        "packets_recv_rate",
        "bytes_sent_rate",
        "bytes_recv_rate",
        "throughput_tx_mbps",
        "throughput_rx_mbps",
    ]

    for feature in low_feats:

        current = safe_float(
            current_features.get(
                feature
            )
        )

        p25 = pstat(
            feature,
            "p25",
        )

        if (
            current is None
            or p25 is None
        ):

            continue

        if current < p25:

            low_count += 1

    if low_count >= 3:

        healthy_latency = True
        healthy_loss = True

        if lat is not None:

            lat_p75 = pstat(
                "latency_ms",
                "p75",
            )

            if lat_p75 is not None:

                healthy_latency = (
                    lat
                    <= max(
                        100.0,
                        lat_p75,
                    )
                )

            else:

                healthy_latency = (
                    lat <= 100.0
                )

        if pl is not None:

            pl_p75 = pstat(
                "packet_loss_pct",
                "p75",
            )

            if pl_p75 is not None:

                healthy_loss = (
                    pl
                    <= max(
                        1.0,
                        pl_p75,
                    )
                )

            else:

                healthy_loss = (
                    pl <= 1.0
                )

        if (
            healthy_latency
            and healthy_loss
            and not spike
        ):

            reasons.append(
                "LOW_TRAFFIC_CONTEXT"
            )

    # ========================================================
    # STRONG FLAG
    # ========================================================

    strong_reasons = {
        "HIGH_PACKET_LOSS",
        "HIGH_LATENCY",
        "MULTI_FEATURE_DEVIATION",
        "TRAFFIC_SPIKE",
    }

    strong = any(
        reason in strong_reasons
        for reason in reasons
    )

    return (
        strong,
        reasons,
    )


# ============================================================
# COLLECTOR
# ============================================================


def run_collector(
    host=None,
    interval=5.0,
    iface_prefer=None,
    output_file=OUTPUT_FILE,
):
    """
    Continuously collect local network metrics
    and run anomaly detection.
    """

    output_file = Path(
        output_file
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    validate_or_create_csv(
        output_file
    )

    # --------------------------------------------------------
    # Interface
    # --------------------------------------------------------

    active_iface = choose_active_interface(
        prefer=iface_prefer
    )

    if active_iface is None:

        print(
            "No active network interface detected."
        )

        return

    print(
        f"Using interface: {active_iface}"
    )

    print(
        f"Writing realtime samples to: "
        f"{output_file}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(
        "Loading anomaly detection model..."
    )

    try:

        clf = load_model()

        if clf is None:

            print(
                "WARNING: No trained model found."
            )

        else:

            print(
                "Model loaded successfully."
            )

    except Exception as error:

        print(
            "MODEL LOAD ERROR: "
            f"{type(error).__name__}: {error}"
        )

        clf = None

    # --------------------------------------------------------
    # Load medians
    # --------------------------------------------------------

    medians = None

    if clf is not None:

        try:

            medians = load_feature_medians()

            print(
                "Feature medians loaded successfully."
            )

        except Exception as error:

            print(
                "WARNING: Could not load feature medians: "
                f"{type(error).__name__}: {error}"
            )

    # --------------------------------------------------------
    # Load model config
    # --------------------------------------------------------

    model_config = load_model_config()

    if model_config is not None:

        config_ok, config_warnings = _validate_model_config(
            model_config
        )

        print(
            "Model configuration loaded successfully."
        )

        for warning in config_warnings:

            print(
                f"WARNING: {warning}"
            )

        if not config_ok:

            print(
                "WARNING: Falling back to safe severity threshold handling."
            )

    else:

        print(
            "WARNING: Model configuration not found."
        )

    # --------------------------------------------------------
    # Load baseline
    # --------------------------------------------------------

    baseline = load_baseline()

    if baseline is not None:

        print(
            "Network baseline loaded."
        )

    else:

        print(
            "WARNING: No network baseline found."
        )

        print(
            "Use --calibrate to create one."
        )

    # --------------------------------------------------------
    # Previous counters
    # --------------------------------------------------------

    prev_counters = None

    consecutive_anomalies = 0

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    try:

        while True:

            row, previous = sample_once(
                active_iface,
                prev_counters,
                host=host,
            )

            if row is not None:

                rates = calculate_rates(
                    row,
                    prev_counters,
                    active_iface,
                )

                features = build_model_features(
                    row,
                    rates,
                )

                # ------------------------------------------------
                # Warmup
                # ------------------------------------------------

                warmup = any(
                    is_missing(
                        features.get(
                            feature
                        )
                    )
                    for feature in (
                        "packets_sent_rate",
                        "packets_recv_rate",
                        "bytes_sent_rate",
                        "bytes_recv_rate",
                    )
                )

                prediction = None
                anomaly_score = None
                model_severity = None

                if (
                    not warmup
                    and clf is not None
                ):

                    (
                        prediction,
                        anomaly_score,
                        model_severity,
                    ) = run_model_inference(
                        features,
                        clf,
                        medians,
                    )

                # ------------------------------------------------
                # Severity
                # ------------------------------------------------

                (
                    severity,
                    consecutive_anomalies,
                    severity_reason,
                ) = determine_severity(
                    anomaly_score,
                    prediction,
                    model_config,
                    consecutive_anomalies,
                    features,
                    baseline,
                    medians,
                )

                # ------------------------------------------------
                # Top deviations
                # ------------------------------------------------

                contributors = explain_deviations(
                    features,
                    baseline,
                    top_n=2,
                    medians=medians,
                )

                # ------------------------------------------------
                # Output row
                # ------------------------------------------------

                output_row = {
                    column: None
                    for column in CANONICAL_COLUMNS
                }

                output_row[
                    "timestamp"
                ] = row.get(
                    "timestamp"
                )

                output_row[
                    "active_interface"
                ] = row.get(
                    "active_interface"
                )

                output_row[
                    "host"
                ] = host

                for feature in MODEL_FEATURE_COLS:

                    output_row[
                        feature
                    ] = features.get(
                        feature
                    )

                output_row[
                    "prediction"
                ] = (
                    int(prediction)
                    if prediction is not None
                    else None
                )

                output_row[
                    "anomaly_score"
                ] = (
                    float(anomaly_score)
                    if anomaly_score is not None
                    else None
                )

                output_row[
                    "severity"
                ] = severity

                output_row[
                    "reason"
                ] = severity_reason

                # ------------------------------------------------
                # Write CSV
                # ------------------------------------------------

                with output_file.open(
                    "a",
                    newline="",
                    encoding="utf-8",
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=CANONICAL_COLUMNS,
                    )

                    writer.writerow(
                        output_row
                    )

                # ------------------------------------------------
                # Console output
                # ------------------------------------------------

                score_text = (
                    f"{anomaly_score:.6f}"
                    if anomaly_score is not None
                    else "N/A"
                )

                prediction_text = (
                    str(prediction)
                    if prediction is not None
                    else "WARMUP"
                )

                tx = safe_float(
                    row.get(
                        "throughput_tx_mbps"
                    )
                )

                rx = safe_float(
                    row.get(
                        "throughput_rx_mbps"
                    )
                )

                latency = safe_float(
                    row.get(
                        "latency_ms"
                    )
                )

                loss = safe_float(
                    row.get(
                        "packet_loss_pct"
                    )
                )

                print(
                    f"{row['timestamp']} | "
                    f"interface={active_iface} | "
                    f"host={host} | "
                    f"latency={latency} ms | "
                    f"loss={loss}% | "
                    f"tx={tx} Mbps | "
                    f"rx={rx} Mbps | "
                    f"prediction={prediction_text} | "
                    f"score={score_text} | "
                    f"severity={severity} | "
                    f"reason={severity_reason}"
                )

                if contributors:

                    print(
                        "  Top deviations: "
                        + ", ".join(
                            contributors
                        )
                    )

            # ----------------------------------------------------
            # Update counters
            # ----------------------------------------------------

            if prev_counters is None:

                prev_counters = {}

            if previous:

                prev_counters.update(
                    previous
                )

            # ----------------------------------------------------
            # Wait
            # ----------------------------------------------------

            time.sleep(
                max(
                    0.1,
                    interval,
                )
            )

    except KeyboardInterrupt:

        print(
            "\nCollector stopped by user."
        )


# ============================================================
# CALIBRATION
# ============================================================


def run_calibrate(
    host=None,
    duration=300,
    interval=5.0,
    iface_prefer=None,
    force=False,
):
    """
    Collect normal network samples and save baseline
    statistics to models/baseline.json.
    """

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline_path = BASELINE_PATH

    # --------------------------------------------------------
    # Existing baseline
    # --------------------------------------------------------

    if (
        baseline_path.exists()
        and not force
    ):

        print(
            f"Baseline already exists at "
            f"{baseline_path}"
        )

        answer = input(
            "Overwrite baseline? "
            "Type 'yes' to confirm: "
        )

        if answer.strip().lower() != "yes":

            print(
                "Calibration aborted."
            )

            print(
                "Use --force to overwrite."
            )

            return

    # --------------------------------------------------------
    # Backup
    # --------------------------------------------------------

    if (
        baseline_path.exists()
        and force
    ):

        timestamp = datetime.now(
            timezone.utc
        ).strftime(
            "%Y%m%d_%H%M%S"
        )

        backup_path = baseline_path.with_name(
            f"baseline_backup_{timestamp}.json"
        )

        try:

            baseline_path.replace(
                backup_path
            )

            print(
                f"Existing baseline backed up to: "
                f"{backup_path}"
            )

        except Exception as error:

            print(
                "WARNING: Could not backup "
                f"existing baseline: {error}"
            )

    # --------------------------------------------------------
    # Interface
    # --------------------------------------------------------

    active_iface = choose_active_interface(
        prefer=iface_prefer
    )

    if active_iface is None:

        print(
            "No active interface found."
        )

        return

    print(
        f"Calibrating interface: "
        f"{active_iface}"
    )

    print(
        f"Duration: {duration} seconds"
    )

    print(
        f"Interval: {interval} seconds"
    )

    print(
        "Keep the network in a normal/typical "
        "state during calibration."
    )

    # --------------------------------------------------------
    # Collection
    # --------------------------------------------------------

    samples = []

    prev_counters = None

    start_time = time.time()

    try:

        while (
            time.time()
            - start_time
            < duration
        ):

            row, previous = sample_once(
                active_iface,
                prev_counters,
                host=host,
            )

            if row is not None:

                rates = calculate_rates(
                    row,
                    prev_counters,
                    active_iface,
                )

                features = build_model_features(
                    row,
                    rates,
                )

                warmup = any(
                    is_missing(
                        features.get(
                            feature
                        )
                    )
                    for feature in (
                        "packets_sent_rate",
                        "packets_recv_rate",
                        "bytes_sent_rate",
                        "bytes_recv_rate",
                    )
                )

                if not warmup:

                    samples.append(
                        features
                    )

                    print(
                        f"Sample {len(samples)} "
                        f"collected"
                    )

            if prev_counters is None:

                prev_counters = {}

            if previous:

                prev_counters.update(
                    previous
                )

            time.sleep(
                max(
                    0.1,
                    interval,
                )
            )

    except KeyboardInterrupt:

        print(
            "\nCalibration interrupted."
        )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not samples:

        print(
            "No valid samples collected."
        )

        return

    # --------------------------------------------------------
    # Save raw normal calibration samples
    # --------------------------------------------------------

    try:
        calibration_df = pd.DataFrame(samples)
        calibration_df = calibration_df[MODEL_FEATURE_COLS]
        calibration_df.to_csv(CALIBRATION_FILE, index=False)
        print(f"Normal calibration dataset saved to: {CALIBRATION_FILE}")
    except Exception as error:
        print(f"WARNING: Could not save calibration dataset: {error}")

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    feature_stats = {}

    for feature in MODEL_FEATURE_COLS:

        values = []

        for sample in samples:

            value = safe_float(
                sample.get(
                    feature
                )
            )

            if value is not None:

                values.append(
                    value
                )

        if not values:
            continue

        array = np.asarray(
            values,
            dtype=float,
        )

        feature_stats[
            feature
        ] = {
            "count": int(
                len(array)
            ),
            "mean": float(
                np.mean(array)
            ),
            "std": float(
                np.std(
                    array,
                    ddof=0,
                )
            ),
            "min": float(
                np.min(array)
            ),
            "p05": float(
                np.percentile(
                    array,
                    5,
                )
            ),
            "p25": float(
                np.percentile(
                    array,
                    25,
                )
            ),
            "p50": float(
                np.percentile(
                    array,
                    50,
                )
            ),
            "p75": float(
                np.percentile(
                    array,
                    75,
                )
            ),
            "p95": float(
                np.percentile(
                    array,
                    95,
                )
            ),
            "max": float(
                np.max(array)
            ),
        }

    # --------------------------------------------------------
    # Baseline object
    # --------------------------------------------------------

    baseline = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "duration_seconds": int(
            duration
        ),

        "sampling_interval_seconds": float(
            interval
        ),

        "interface": active_iface,

        "host": host,

        "number_of_samples": int(
            len(samples)
        ),

        "features": feature_stats,
    }

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    try:

        with baseline_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                baseline,
                file,
                indent=2,
            )

        print(
            "\nBaseline saved successfully:"
        )

        print(
            baseline_path.resolve()
        )

        print(
            f"Valid samples: {len(samples)}"
        )

    except Exception as error:

        print(
            "Could not save baseline: "
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# COMMAND LINE
# ============================================================


def main():
    """
    Command-line interface.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Real-time local network metrics "
            "collector with anomaly detection."
        )
    )

    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help=(
            "Host to ping for latency and "
            "packet loss. Example: 8.8.8.8"
        ),
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help=(
            "Sampling interval in seconds."
        ),
    )

    parser.add_argument(
        "--iface",
        type=str,
        default=None,
        help=(
            "Preferred network interface."
        ),
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Optional realtime CSV output path."
        ),
    )

    parser.add_argument(
        "--calibrate",
        action="store_true",
        help=(
            "Collect baseline network statistics."
        ),
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=300,
        help=(
            "Calibration duration in seconds."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Overwrite an existing baseline."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Output path
    # --------------------------------------------------------

    output_file = (
        OUTPUT_FILE
        if args.output is None
        else Path(args.output)
    )

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    if args.calibrate:

        run_calibrate(
            host=args.host,
            duration=args.duration,
            interval=args.interval,
            iface_prefer=args.iface,
            force=args.force,
        )

        return

    # --------------------------------------------------------
    # Collector
    # --------------------------------------------------------

    run_collector(
        host=args.host,
        interval=args.interval,
        iface_prefer=args.iface,
        output_file=output_file,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()