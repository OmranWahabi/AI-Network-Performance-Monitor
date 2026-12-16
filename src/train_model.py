"""Train script for Network-Anomaly-Detector.

This script trains a `RobustScaler + IsolationForest` pipeline on
normal samples, computes feature medians, and derives anomaly-score
thresholds using target false-positive rates measured on a held-out
normal validation set.

The thresholds are chosen so that the held-out normal false-positive
rate does not exceed the configured targets. This is a principled way
to control the operational false-positive rate instead of arbitrarily
increasing thresholds.

Usage:
    python src\\train_model.py [--dataset data/network_metrics.csv] [--warning-fpr 0.01] [--critical-fpr 0.001]

Outputs:
 - models/isolation_forest.joblib
 - models/feature_medians.csv
 - models/model_config.json

Notes:
 - Keeps the existing pipeline shape: RobustScaler + IsolationForest
 - Keeps `anomaly_score = -IsolationForest.decision_function`
 - Does not retrain the monitoring code; `network_monitor.py` remains compatible
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.model import (
    MODEL_FEATURE_COLS,
    build_model,
    clean_features,
    save_feature_medians,
    MODEL_DIR,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_DATASET = DATA_DIR / "calibration_normal.csv"
MODEL_FILE = MODEL_DIR / "isolation_forest.joblib"
MEDIANS_FILE = MODEL_DIR / "feature_medians.csv"
CONFIG_FILE = MODEL_DIR / "model_config.json"


def find_threshold_for_fpr(normal_scores: np.ndarray, target_fpr: float) -> float:
    """Return the threshold t such that fraction of normal_scores >= t <= target_fpr.

    Equivalent to the (1 - target_fpr) percentile but implemented robustly.
    """

    if len(normal_scores) == 0:
        raise ValueError("No normal scores provided")

    # percentile is 100*(1 - target_fpr)
    pct = max(0.0, min(100.0, 100.0 * (1.0 - target_fpr)))
    return float(np.percentile(normal_scores, pct))


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
    }


def main(dataset_path: Path, warning_fpr: float, critical_fpr: float) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    # Validate features
    missing = [f for f in MODEL_FEATURE_COLS if f not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required features: {missing}")

    # Separate known anomalies when available
    if "is_anomaly" in df.columns:
        is_anom = pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
        normal_df = df[is_anom == 0].copy()
        anomaly_df = df[is_anom == 1].copy()
    else:
        normal_df = df.copy()
        anomaly_df = pd.DataFrame(columns=df.columns)

    print(f"Dataset rows: {len(df)} normal: {len(normal_df)} anomalies: {len(anomaly_df)}")

    X_normal = clean_features(normal_df)

    # chronological / simple split: 80% train, 20% validation
    split = int(len(X_normal) * 0.8) if len(X_normal) >= 5 else 0

    X_train = X_normal.iloc[:split].copy() if split > 0 else X_normal.copy()
    X_val = X_normal.iloc[split:].copy() if split > 0 else X_normal.iloc[0:0].copy()

    print(f"Training normal rows: {len(X_train)}; Validation normal rows: {len(X_val)}")

    # Save medians from training set
    medians = X_train.median()
    save_feature_medians(medians)

    # Train
    clf = build_model()
    clf.fit(X_train)
    joblib.dump(clf, MODEL_FILE)
    print(f"Saved model to: {MODEL_FILE}")

    # Compute anomaly scores (larger == more anomalous)
    # Use training set for robustness but evaluate thresholds on validation set if available
    train_scores = -clf.decision_function(X_train)

    if len(X_val) > 0:
        val_scores = -clf.decision_function(X_val)
    else:
        val_scores = train_scores

    # Determine thresholds to meet target false-positive rates on validation normals
    warning_threshold = find_threshold_for_fpr(val_scores, warning_fpr)
    critical_threshold = find_threshold_for_fpr(val_scores, critical_fpr)

    # Ensure ordering
    if critical_threshold <= warning_threshold:
        # Push critical a bit above warning
        spread = max(abs(warning_threshold) * 0.25, 0.01)
        critical_threshold = warning_threshold + spread

    thresholds = {
        "normal": float(np.percentile(train_scores, 50)),
        "warning": float(warning_threshold),
        "critical": float(critical_threshold),
    }

    # Evaluation on validation normals
    normal_pred_val = (val_scores >= thresholds["warning"]).astype(int)
    normal_fpr = float(normal_pred_val.mean()) if len(normal_pred_val) else 0.0

    metrics = {
        "normal_false_positive_rate": normal_fpr,
    }

    # Evaluate on known anomalies if present
    if len(anomaly_df) > 0:
        X_anom = clean_features(anomaly_df)
        anom_scores = -clf.decision_function(X_anom)
        anom_pred = (anom_scores >= thresholds["warning"]).astype(int)
        anomaly_recall = float(anom_pred.mean())
        metrics["known_anomaly_detection_rate"] = anomaly_recall

        # Combined classification style metrics for diagnostic purposes
        y_true = np.concatenate([np.zeros(len(val_scores), dtype=int), np.ones(len(anom_scores), dtype=int)])
        y_pred = np.concatenate([normal_pred_val, anom_pred])
        metrics.update(evaluate_metrics(y_true, y_pred))

    # Save config
    config = {
        "feature_cols": MODEL_FEATURE_COLS,
        "thresholds": thresholds,
        "threshold_method": "validation_fpr",
        "threshold_targets": {"warning_fpr": warning_fpr, "critical_fpr": critical_fpr},
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_samples": int(len(X_train)),
        "validation_samples": int(len(X_val)),
        "normal_samples": int(len(normal_df)),
        "known_anomaly_samples": int(len(anomaly_df)),
        "model_type": "RobustScaler + IsolationForest",
        "score_definition": "anomaly_score = -IsolationForest.decision_function",
        "metrics": metrics,
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("Model configuration saved to:", CONFIG_FILE)
    print("Thresholds:")
    print(json.dumps(thresholds, indent=2))
    print("Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--warning-fpr", type=float, default=0.01, help="Target false-positive rate for WARNING")
    parser.add_argument("--critical-fpr", type=float, default=0.001, help="Target false-positive rate for CRITICAL")
    args = parser.parse_args()

    main(Path(args.dataset), args.warning_fpr, args.critical_fpr)
